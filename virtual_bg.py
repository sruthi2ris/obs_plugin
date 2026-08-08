import cv2
import numpy as np
import mediapipe as mp
import os
import threading
import time


class VirtualBackground:
    def __init__(self, background_dir="backgrounds", model_selection=0):
        self.segmentor = mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=model_selection)

        self.bg_images = []
        self.bg_index = 0
        self._bg_cache_key = None
        self._bg_cached = None

        self._has_guided = hasattr(cv2, "ximgproc")
        self._prev_gray_small = None
        self._smooth_mask = None
        self._core_ema = None
        self._hold_frames = 0
        self._cooldown = 0
        self._need_freeze = False
        self._veto = None
        self._veto_max = 20.0
        self._hold_map = None
        self._sil_full = None
        self._sil_age = None
        self._sil_rise = 0.40
        self._sil_fall = 0.30
        self._sil_age_cap = 60.0
        self._orange_on = True
        self._detached_ratio = 0.0
        self._flow_tick = 0
        self._flow_cache = (None, None)
        self._motion_ema = None
        self._disagree_frac = 0.0
        self._last_good_output = None
        self._last_good_mask = None
        self._frame_gray = None

        self._load_backgrounds(background_dir)

    def _load_backgrounds(self, bg_dir):
        import glob
        if os.path.isdir(bg_dir):
            for p in sorted(glob.glob(os.path.join(bg_dir, "*.*"))):
                img = cv2.imread(p)
                if img is not None:
                    self.bg_images.append(img)
                    print(f"Loaded: {os.path.basename(p)}")
        if not self.bg_images:
            self.bg_images.append(None)

    def next_background(self):
        self.bg_index = (self.bg_index + 1) % len(self.bg_images)

    def prev_background(self):
        self.bg_index = (self.bg_index - 1) % len(self.bg_images)

    def get_current_bg(self, frame_shape):
        key = (frame_shape[1], frame_shape[0])
        if self._bg_cache_key != key:
            bg = self.bg_images[self.bg_index]
            if bg is None:
                self._bg_cached = np.full((*frame_shape[:2], 3), (0, 255, 0), dtype=np.uint8)
            else:
                self._bg_cached = cv2.resize(bg, key)
            self._bg_cache_key = key
        return self._bg_cached

    def compose_frame(self, frame):
        output, mask, frozen = self.process_frame(frame)
        if frozen and self._last_good_output is not None:
            return self._last_good_output, self._last_good_mask, True
        self._last_good_output = output
        self._last_good_mask = mask
        return output, mask, False

    def process_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # fixed segmentation input (~640px long side) for stable, minimal cost
        h, w = frame.shape[:2]
        scale = 640.0 / max(h, w)
        if scale < 1.0:
            rgb = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))))
        rgb.flags.writeable = False
        self._frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        mask = self.segmentor.process(rgb).segmentation_mask
        mask = self._refine_mask(mask, frame, guide=frame)

        bg = self.get_current_bg(frame.shape)
        alpha = np.stack(((mask * 255).astype(np.uint8),) * 3, axis=-1)
        inv_alpha = 255 - alpha
        output = cv2.add(cv2.multiply(frame, alpha, scale=1 / 255, dtype=cv2.CV_8U),
                         cv2.multiply(bg, inv_alpha, scale=1 / 255, dtype=cv2.CV_8U))
        return output, mask, self._need_freeze

    def _propagate(self, sw, sh):
        cur_gray = cv2.resize(self._frame_gray, (sw, sh))
        if self._prev_gray_small is None or self._smooth_mask is None:
            return None, None
        fw, fh = max(2, sw // 2), max(2, sh // 2)
        if fw != sw or fh != sh:
            c_small = cv2.resize(cur_gray, (fw, fh))
            p_small = cv2.resize(self._prev_gray_small, (fw, fh))
            flow = cv2.calcOpticalFlowFarneback(p_small, c_small, None,
                                                0.5, 2, 13, 2, 5, 1.2, 0)
            back = cv2.calcOpticalFlowFarneback(c_small, p_small, None,
                                                0.5, 2, 13, 2, 5, 1.2, 0)
            flow = cv2.resize(flow, (sw, sh))
            back = cv2.resize(back, (sw, sh))
        else:
            flow = cv2.calcOpticalFlowFarneback(self._prev_gray_small, cur_gray, None,
                                                0.5, 2, 13, 2, 5, 1.2, 0)
            back = cv2.calcOpticalFlowFarneback(cur_gray, self._prev_gray_small, None,
                                                0.5, 2, 13, 2, 5, 1.2, 0)
        gx, gy = np.meshgrid(np.arange(sw), np.arange(sh))
        map_x = (gx + flow[..., 0]).astype(np.float32)
        map_y = (gy + flow[..., 1]).astype(np.float32)
        prev_small = self._smooth_mask.astype(np.float32)
        warped = cv2.remap(prev_small, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)

        back_x = cv2.remap(back[..., 0], map_x, map_y,
                           interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        back_y = cv2.remap(back[..., 1], map_x, map_y,
                           interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        round_err = np.sqrt(np.square(flow[..., 0] + back_x) +
                            np.square(flow[..., 1] + back_y))
        reliable = np.clip(1.0 - round_err / 4.0, 0.0, 1.0).astype(np.float32)
        return warped, reliable

    def _person_shape(self, small):
        """Binary person shape: foreground pixels connected to a confident core
        near the frame centre. Detached background objects (wooden wall, pillow)
        are dropped no matter how high they score, because they never connect to
        the person. A size gate also rejects a woolly "whole background" blob."""
        sh, sw = small.shape

        core = (small >= 0.55).astype(np.uint8)
        core = cv2.morphologyEx(core, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        nc, labels = cv2.connectedComponents(core, connectivity=8)
        cx0, cx1 = int(sw * 0.20), int(sw * 0.80)
        best, best_area = 0, 0
        for l in range(1, nc):
            band = cv2.countNonZero(((labels == l).astype(np.uint8))[int(sh * 0.15):int(sh * 0.88), cx0:cx1])
            if band == 0:
                continue
            area = int(np.count_nonzero(labels == l))
            if area > best_area:
                best, best_area = l, area

        occupied = labels == best if best > 0 else (small >= 0.30)
        if not occupied.any():
            occupied = np.zeros((sh, sw), dtype=bool)
            occupied[int(sh * 0.4):int(sh * 0.9), max(0, sw // 2 - 4):min(sw, sw // 2 + 4)] = True

        self._last_anchor = best
        for t in (0.34, 0.45, 0.55):
            grow = (small >= t).astype(np.uint8)
            grow = cv2.morphologyEx(grow, cv2.MORPH_CLOSE,
                                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            gn, glab = cv2.connectedComponents(grow, connectivity=8)
            ys, xs = np.nonzero(occupied)
            if len(xs) == 0:
                break
            seed_lbl = int(glab[ys[len(ys) // 2], xs[len(xs) // 2]])
            mask = glab == seed_lbl
            if mask.mean() <= 0.45:
                return mask
        return mask

    def _mark_orange(self, frame, small):
        """Boolean map (¼-res) of warm-orange pixels in the bottom strip — the
        pillow/linnen zone. Deep person pixels (>= 0.6 confidence, e.g. a torso
        edge) are never flagged so an orange dress survives."""
        sh, sw = small.shape
        hsv = cv2.cvtColor(cv2.resize(frame, (sw, sh)), cv2.COLOR_BGR2HSV)
        h = hsv[..., 0].astype(np.float32)
        s = hsv[..., 1].astype(np.float32) / 255.0
        v = hsv[..., 2].astype(np.float32) / 255.0
        warm = (h > 5) & (h < 40) & (s > 0.45) & (v > 0.30) & (v < 0.95)
        warm = warm & (small < 0.6)
        m = np.zeros((sh, sw), dtype=np.uint8)
        m[int(sh * 0.88):, :] = 1
        m = m & warm.astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        return m > 0

    @staticmethod
    def _fill_holes(bin_img):
        num, labels = cv2.connectedComponents((1 - bin_img).astype(np.uint8), connectivity=4)
        border = set(labels[0, :].tolist()) | set(labels[-1, :].tolist()) \
            | set(labels[:, 0].tolist()) | set(labels[:, -1].tolist())
        out = bin_img.copy()
        for lbl in range(1, num):
            if lbl not in border:
                out[labels == lbl] = 1.0
        return out

    def _finalize_alpha(self, s, h, w):
        """Turn a soft 0..1 mask into a clean matte.

        The silhouette is built generously (>= 0.40) so soft-but-real subject
        regions (clothing, hair, neck) survive. The whole silhouette interior is
        hard-opaque (alpha = 1.0) — the subject is NEVER transparent. Soft alpha
        exists only in a 1px band strictly outside the silhouette; beyond that
        background is fully cleared. Hysteresis + the temporal veto-hold prevent
        silhouette flicker, and a bounded recall means a stale foreground vote
        (a wooden wall or pillow that once crossed the gate) expires after ~2s
        instead of being locked in forever.
        """
        sh4, sw4 = max(2, h // 4), max(2, w // 4)
        sq = cv2.resize(s, (sw4, sh4), interpolation=cv2.INTER_LINEAR)
        rise = sq >= self._sil_rise
        fall = sq < self._sil_fall
        if self._sil_full is None or self._sil_age is None:
            sil = rise
            self._sil_age = np.zeros((sh4, sw4), dtype=np.float32)
        else:
            self._sil_age = np.where(rise, 0.0, self._sil_age + 1.0)
            # a block only expires once it has ALSO dropped below the hard
            # background threshold (-fall). Mid-confidence person regions
            # (hands, hair at 0.30-0.39) are held instead of being erased
            # after ~2s and slowly replaced by the real background.
            expired = (self._sil_age > self._sil_age_cap) & fall
            sil = (self._sil_full | rise) & ~expired
        self._sil_full = sil

        if self._hold_map is not None:
            sil = sil | (self._hold_map > 0.5)

        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        closed_s = cv2.morphologyEx(sil.astype(np.uint8), cv2.MORPH_CLOSE, k3, iterations=1)
        closed_s = (self._fill_holes(closed_s.astype(np.float32)) > 0.5).astype(np.uint8)
        outer_s = cv2.dilate(closed_s, k3, iterations=1)

        up = cv2.resize(outer_s, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        closed = up >= 0.5
        rim = (up > 0.25) & ~closed

        alpha = np.zeros_like(s, dtype=np.float32)
        alpha[closed] = 1.0
        alpha[rim] = np.clip((s[rim] - 0.35) / (0.70 - 0.35), 0.0, 1.0)
        return alpha

    def _refine_mask(self, mask, frame, guide=None):
        h, w = frame.shape[:2]
        sw, sh = w // 4, h // 4

        self._need_freeze = False

        small = cv2.resize(mask, (sw, sh))
        small = cv2.GaussianBlur(small, (5, 5), 0)

        # Orange-object kill (pillow zone, bottom strip). Anything here that we
        # are not already committed to as person gets erased before the person
        # shape is built, so an orange pillow can never join the silhouette.
        if self._orange_on:
            # Only trust the pillow wipe when a person is actually present
            # (a confident core seen recently); otherwise hands resting in
            # the lap are warm-orange too and must survive.
            if self._core_ema is not None and self._core_ema > 0.05:
                orange = self._mark_orange(frame, small)
                if orange.any():
                    if self._sil_full is not None:
                        prev_sil = cv2.resize(self._sil_full.astype(np.float32), (sw, sh),
                                              interpolation=cv2.INTER_LINEAR) > 0.5
                        orange = orange & ~prev_sil
                    small = small * np.where(orange, 0.0, 1.0)

        # Anchored person shape: only foreground connected to a confident core
        # near the frame centre. Detached wooden boards and the pillow die here.
        shape = self._person_shape(small)
        self._detached_ratio = float(((small >= 0.45) & ~shape).mean())

        _, bin = cv2.threshold(small, 0.45, 1.0, cv2.THRESH_BINARY)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        closed = cv2.morphologyEx(bin, cv2.MORPH_CLOSE, k, iterations=1)
        closed = self._fill_holes(closed)
        # confident pixels (solid hand/limb) survive even if disconnected from
        # the central core; only mid-confidence clutter is shape-gated.
        # Anything already confirmed as the person last frame keeps surviving
        # as long as it still scores >= 0.45, so hands that jitter between
        # 0.45-0.59 no longer blink out frame-to-frame.
        prev_held = np.zeros_like(shape, dtype=np.uint8)
        if self._sil_full is not None and self._sil_full.shape == shape.shape:
            prev_held = self._sil_full.astype(np.uint8)
        keep = np.maximum(shape, (small >= 0.60).astype(np.uint8))
        keep = np.maximum(keep, (prev_held & (small >= 0.45).astype(np.uint8)).astype(np.uint8))
        closed = closed * (cv2.dilate(keep.astype(np.uint8), k, iterations=1) > 0)
        closed = self._fill_holes(closed)

        eroded = cv2.erode(closed, k, iterations=1)
        filled = np.maximum(eroded, small)
        filled = filled * keep.astype(np.float32)

        if guide is not None:
            if self._has_guided:
                g = cv2.resize(cv2.cvtColor(guide, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0, (sw, sh))
                filled = cv2.ximgproc.guidedFilter(g, filled.astype(np.float32), radius=4, eps=1e-2)
            else:
                filled = cv2.bilateralFilter(filled.astype(np.float32), 5, 0.1, 0.1)

        # B: interior opacity floor — deep eroded core is never see-through
        filled = np.maximum(filled, np.where(eroded > 0, 0.85, 0.0))

        # C: re-fill pockets that 1/4-res erosion re-opened, padded 1px
        core_b = (filled > 0.45).astype(np.float32)
        holes = self._fill_holes(core_b)
        pad = cv2.dilate(holes - core_b, np.ones((3, 3), np.uint8), iterations=1)
        filled = np.maximum(filled, np.where(pad > 0, 0.7, 0.0))

        # Motion-gated optical flow: run Farneback only when the frame changes
        # enough (or periodically), so a static webcam scene skips it entirely.
        if self._flow_cache[0] is None:
            need_flow = True
        else:
            motion = float(np.abs(cv2.resize(self._frame_gray, (sw, sh)) - self._prev_gray_small).mean())
            self._motion_ema = motion if self._motion_ema is None else \
                0.7 * self._motion_ema + 0.3 * motion
            need_flow = self._motion_ema > 0.012 or self._flow_tick % 4 == 0
        if need_flow:
            prior, reliable = self._propagate(sw, sh)
            self._flow_cache = (prior, reliable)
        else:
            prior, reliable = self._flow_cache
        self._flow_tick += 1

        person_core = float((small >= 0.6).mean())

        if prior is None:
            self._smooth_mask = filled.astype(np.float64)
            self._core_ema = person_core
            self._prev_gray_small = cv2.resize(self._frame_gray, (sw, sh))
            self._disagree_frac = 0.0
            self._hold_map = None
            return self._finalize_alpha(self._upscale(self._smooth_mask, h, w), h, w)

        if self._cooldown > 0:
            self._cooldown -= 1

        if (self._core_ema is not None and self._core_ema > 0.05
                and person_core < 0.5 * self._core_ema
                and self._hold_frames == 0 and self._cooldown == 0):
            self._hold_frames = 2

        if self._hold_frames > 0:
            self._hold_frames -= 1
            self._need_freeze = True
            self._smooth_mask = prior.astype(np.float64)
            self._veto = None
            self._hold_map = None
            self._disagree_frac = 0.0
            if self._hold_frames == 0:
                self._cooldown = 3
        else:
            self._core_ema = 0.9 * self._core_ema + 0.1 * person_core
            conf = np.abs(filled - 0.5) * 2.0
            p = np.clip(0.30 + (0.35 - conf) * 1.4, 0.03, 0.5) * reliable
            p = np.maximum(p, 0.05)  # D: flow breakdown can't zero the prior

            # A: local disagreement veto — model says bg, flow says person is still here
            veto_now = (prior > 0.6) & (filled < 0.2) & (reliable > 0.5)
            if self._veto is None:
                self._veto = np.zeros((sh, sw), dtype=np.float32)
            self._veto = np.where(veto_now, self._veto + 1.0, 0.0)
            hold = veto_now & (self._veto <= self._veto_max)
            self._hold_map = hold
            p = np.where(hold, 1.0, p)
            self._disagree_frac = float(len(np.flatnonzero(hold)) / (sw * sh))

            self._smooth_mask = (1 - p) * filled.astype(np.float64) + p * prior.astype(np.float64)

        self._prev_gray_small = cv2.resize(self._frame_gray, (sw, sh))
        return self._finalize_alpha(self._upscale(self._smooth_mask, h, w), h, w)

    @staticmethod
    def _upscale(mask, h, w):
        return cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)

    def _leak_report(self, frame, mask):
        """Text description of what the silhouette currently keeps, so the user
        can paste it back without transferring images. Lists every foreground
        blob that is NOT the person core, with size, position and color."""
        h, w = mask.shape
        fg = (mask >= 0.5).astype(np.uint8)
        nc, labels = cv2.connectedComponents(fg, connectivity=8)
        cy0, cy1 = int(h * 0.15), int(h * 0.85)
        cx0, cx1 = int(w * 0.25), int(w * 0.75)
        core_lbl, core_area = 0, 0
        for l in range(1, nc):
            m = (labels == l)
            if m[cy0:cy1, cx0:cx1].sum() == 0:
                continue
            area = int(m.sum())
            if area > core_area:
                core_area, core_lbl = area, l
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        rows = [f"FG blobs={nc - 1} person-core=#{core_lbl} area={core_area}"
                + f" fg_frac={(fg.mean() * 100):.1f}%"]
        for l in range(1, nc):
            if l == core_lbl:
                continue
            m = labels == l
            area = int(m.sum())
            if area < 120:
                continue
            ys, xs = np.nonzero(m)
            pt = frame[m]
            hp = hsv[m]
            b = pt[:, 0].mean(); g = pt[:, 1].mean(); r = pt[:, 2].mean()
            hh = hp[:, 0].mean()
            warm = float(((hp[:, 0] > 5) & (hp[:, 0] < 40) & (hp[:, 1] > 110)).mean())
            rows.append(
                f"blob#{l} area={area} box=({int(xs.min())},{int(ys.min())})-"
                f"({int(xs.max())},{int(ys.max())}) "
                f"BGR=({b:.0f},{g:.0f},{r:.0f}) H={hh:.0f} warm={warm:.2f}")
        return "\n".join(rows)

    def _open_camera(self, camera_index=0):
        """Open a working capture device. Tries DirectShow first, falls back to
        the default backend, and scans other indices. Returns (cap, idx) or
        (None, -1) with clear diagnostics (e.g. camera held by OBS)."""
        tries = [cv2.CAP_DSHOW, 0, cv2.CAP_MSMF, cv2.CAP_V4L2]
        if camera_index >= 0:
            for api in tries:
                cap = cv2.VideoCapture(camera_index, api) if api else cv2.VideoCapture(camera_index)
                if cap.isOpened() and cap.read()[0]:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    return cap, camera_index
                cap.release()
        for idx in range(6):
            if idx == camera_index:
                continue
            for api in tries:
                cap = cv2.VideoCapture(idx, api) if api else cv2.VideoCapture(idx)
                if cap.isOpened() and cap.read()[0]:
                    print(f"Camera #{camera_index} unavailable; using index {idx} instead")
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    return cap, idx
                cap.release()
        return None, camera_index

    def run_camera(self, camera_index=0, backend="unitycapture", benchmark=False, record_dir=None,
                   show_preview=True, headless=False):
        import pyvirtualcam

        cap, used_idx = self._open_camera(camera_index)
        if cap is None:
            print("Error: Cannot open camera")
            print("  - If OBS has a Video Capture Device source using your webcam,")
            print("    it locks the camera and this app cannot open it. Close that source")
            print("    (or stop the OBS virtual camera during streaming) and run again.")
            print("  - Or the requested index is wrong; try: virtual_bg.py 2  (other indexes: 0-5)")
            return
        print(f"Using camera index {used_idx}")
        frame_w = 768
        frame_h = 432
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_h)

        print("Controls: q=quit  n=next bg  p=prev bg  s=save snapshot  l=leak report  v=preview on/off")
        if record_dir:
            os.makedirs(record_dir, exist_ok=True)
            print(f"Recording raw+output+mask snapshots to {record_dir}")

        try:
            cam = pyvirtualcam.Camera(width=frame_w, height=frame_h, fps=30, backend=backend)
        except RuntimeError:
            cam = pyvirtualcam.Camera(width=frame_w, height=frame_h, fps=30)
        print(f"Virtual camera: {cam.device}")
        if headless:
            print("Headless mode: no preview window. In OBS add a source:")
            print(f"  Video Capture Device -> {cam.device}")
        else:
            print(f"Preview window shows the feed; add source '{cam.device}' in OBS.")

        log = None
        if benchmark:
            log = open("bg_leakage_log.csv", "a")
            if os.path.getsize("bg_leakage_log.csv") == 0:
                log.write("frame,area_ratio,alpha_mean,alpha_std,core_ratio,"
                          "frozen,disagree_frac,inside_alpha_avg,detached_ratio\n")

        n = 0
        fc = 0
        snap_n = 0

        # Watchdog: prints where the loop is stuck if no frame flows for 5s
        hb = {"t": time.time(), "stage": "init"}

        def _watchdog():
            while True:
                time.sleep(3)
                dt = time.time() - hb["t"]
                if dt > 5.0:
                    print(f"[watchdog] no frame for {dt:.0f}s (blocked at '{hb['stage']}')")
                    if hb["stage"] == "cap.read":
                        print("  -> the webcam is not delivering frames. Another app or a leftover")
                        print("     process may hold it (close/replug the camera, close other apps).")
                    elif hb["stage"] == "cam.send":
                        print("  -> OBS is not consuming 'Unity Video Capture'. Make sure the")
                        print("     Video Capture Device source is active and not paused.")

        def save_snapshot(frame, output, mask):
            nonlocal snap_n
            snap_n += 1
            base = os.path.join(record_dir, f"{snap_n:04d}") if record_dir else f"saved_{snap_n}"
            cv2.imwrite(f"{base}_src.png", frame)
            cv2.imwrite(f"{base}_out.png", output)
            cv2.imwrite(f"{base}_mask.png", (mask * 255).astype(np.uint8))
            print(f"Saved snapshot {base}_*.png")

        threading.Thread(target=_watchdog, daemon=True).start()

        fail_read = 0
        last_t = time.time()
        last_fc = 0
        try:
            while True:
                hb["stage"] = "cap.read"
                ret, frame = cap.read()
                if not ret:
                    fail_read += 1
                    if fail_read >= 30:
                        print("Camera stopped delivering frames (30 reads failed).")
                        print("Is it locked by another app? Close the app / replug the camera and rerun.")
                        break
                    continue
                fail_read = 0
                hb["t"] = time.time()
                if frame.shape[1] != frame_w or frame.shape[0] != frame_h:
                    frame = cv2.resize(frame, (frame_w, frame_h), interpolation=cv2.INTER_LINEAR)
                fc += 1

                output, mask, frozen = self.compose_frame(frame)

                if benchmark and log:
                    n += 1
                    core = float((mask >= 0.6).mean())
                    inside = mask[mask >= 0.5]
                    inside_avg = float(inside.mean()) if inside.size else 0.0
                    log.write(f"{n},{float((mask > 0.5).mean()):.4f},{mask.mean():.4f},"
                              f"{mask.std():.4f},{core:.4f},{int(frozen)},{self._disagree_frac:.4f},"
                              f"{inside_avg:.4f},{self._detached_ratio:.4f}\n")
                    log.flush()

                if record_dir and fc % 30 == 0:
                    save_snapshot(frame, output, mask)

                # lightweight preview (small, rebuilt every 6th frame); 'v' toggles.
                # waitKey polled every 2nd frame — it can block the loop on a busy GUI.
                if show_preview and not headless and fc % 6 == 0:
                    cv2.imshow("Virtual Background (preview)", cv2.resize(output, (640, 360)))
                if headless:
                    key = 0
                elif fc % 2 == 0:
                    key = cv2.waitKey(1) & 0xFF
                else:
                    key = 0
                if key == ord('n'):
                    self.next_background()
                elif key == ord('p'):
                    self.prev_background()
                elif key == ord('s'):
                    save_snapshot(frame, output, mask)
                elif key == ord('o'):
                    self._orange_on = not self._orange_on
                    print("Orange pillow kill: ON" if self._orange_on else "Orange pillow kill: OFF")
                elif key == ord('l'):
                    try:
                        print(self._leak_report(frame, mask))
                    except Exception as e:
                        print("leak report failed:", e)
                elif key == ord('v'):
                    show_preview = not show_preview
                    print("Preview: ON" if show_preview else "Preview: OFF")
                elif key == ord('q'):
                    break

                hb["stage"] = "cam.send"
                try:
                    cam.send(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
                except Exception as e:
                    print("cam.send failed:", e)
                    break
                hb["t"] = time.time()

                if fc - last_fc >= 60:
                    fps = (fc - last_fc) / (time.time() - last_t)
                    print(f"[live] {fps:.0f} fps (frames={fc}) — streaming to {cam.device}")
                    last_t = time.time()
                    last_fc = fc
        except KeyboardInterrupt:
            print("Stopped by user (cam closed cleanly)")
        finally:
            cap.release()
            cam.close()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="OBS virtual background with leak suppression")
    ap.add_argument("camera", nargs="?", type=int, default=0)
    ap.add_argument("backend", nargs="?", default="unitycapture")
    ap.add_argument("--model-selection", type=int, default=0, choices=[0, 1],
                    help="MediaPipe SelfieSegmentation model: 0 general, 1 general/broader selfie")
    ap.add_argument("--benchmark", action="store_true",
                    help="append per-frame stats to bg_leakage_log.csv")
    ap.add_argument("--record", metavar="DIR", default=None,
                    help="write source/output/mask snapshot PNGs every 30 frames + on 's'")
    ap.add_argument("--no-orange", action="store_true",
                    help="disable the bottom-strip orange-pillow removal rule")
    ap.add_argument("--no-preview", action="store_true",
                    help="start without the preview window (virtual cam only)")
    ap.add_argument("--headless", action="store_true",
                    help="no preview window, no keyboard handling — fastest, OBS-only")
    args = ap.parse_args()

    bg_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backgrounds")
    vb = VirtualBackground(bg_dir, model_selection=args.model_selection)
    vb._orange_on = not args.no_orange
    print(f"model_selection={args.model_selection}")
    print("Orange pillow kill: ON" if vb._orange_on else "Orange pillow kill: OFF")
    vb.run_camera(args.camera, args.backend, args.benchmark, args.record,
                  not args.no_preview, args.headless)