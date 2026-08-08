import cv2
import numpy as np
import mediapipe as mp
import os
import sys

class VirtualBackground:
    def __init__(self, background_dir="backgrounds"):
        self.segmentor = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0)
        self._smooth_mask = None
        self._prev_gray_small = None
        self._area_ema = None
        self._hold_frames = 0
        self._has_guided = hasattr(cv2, "ximgproc")

        self.bg_images = []
        self.bg_index = 0
        self._bg_cache_key = None
        self._bg_cached = None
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

    def process_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        self._frame_gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0,
                                      (frame.shape[1], frame.shape[0]))
        mask = self.segmentor.process(rgb).segmentation_mask
        mask = self._refine_mask(mask, frame.shape, guide=frame)

        bg = self.get_current_bg(frame.shape)
        alpha = np.stack(((mask * 255).astype(np.uint8),) * 3, axis=-1)
        inv_alpha = 255 - alpha
        output = cv2.add(cv2.multiply(frame, alpha, scale=1 / 255, dtype=cv2.CV_8U),
                         cv2.multiply(bg, inv_alpha, scale=1 / 255, dtype=cv2.CV_8U))
        return output, mask

    def _propagate(self, sw, sh):
        cur_gray = cv2.resize(self._frame_gray, (sw, sh))
        if self._prev_gray_small is None or self._smooth_mask is None:
            return None
        flow = cv2.calcOpticalFlowFarneback(self._prev_gray_small, cur_gray, None,
                                            0.5, 3, 15, 3, 5, 1.2, 0)
        mag = cv2.magnitude(flow[..., 0], flow[..., 1])
        gx, gy = np.meshgrid(np.arange(sw), np.arange(sh))
        map_x = (gx + flow[..., 0]).astype(np.float32)
        map_y = (gy + flow[..., 1]).astype(np.float32)
        prev_small = self._smooth_mask.astype(np.float32)
        warped = cv2.remap(prev_small, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        return warped, mag

    def _refine_mask(self, mask, shape, guide=None):
        h, w = shape[:2]
        sw, sh = w // 4, h // 4

        small = cv2.resize(mask, (sw, sh))
        small = cv2.GaussianBlur(small, (5, 5), 0)

        _, bin = cv2.threshold(small, 0.45, 1.0, cv2.THRESH_BINARY)
        
        # Use a much smaller 3x3 kernel instead of 5x5 so we don't aggressively 
        # erode and cut off the edges of the foreground (arms, hair).
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        closed = cv2.morphologyEx(bin, cv2.MORPH_CLOSE, k, iterations=1)

        eroded = cv2.erode(closed, k, iterations=1)
        filled = np.maximum(eroded, small)

        if guide is not None:
            if self._has_guided:
                g = cv2.resize(cv2.cvtColor(guide, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0, (sw, sh))
                filled = cv2.ximgproc.guidedFilter(g, filled.astype(np.float32), radius=4, eps=1e-2)
            else:
                filled = cv2.bilateralFilter(filled.astype(np.float32), 5, 0.1, 0.1)

        res = self._propagate(sw, sh)
        if res is None:
            self._smooth_mask = filled.astype(np.float64)
            self._area_ema = float((filled > 0.5).mean())
            self._prev_gray_small = cv2.resize(self._frame_gray, (sw, sh))
            return self._upscale(self._smooth_mask, h, w)
        prior, mag = res

        motion = np.clip(cv2.GaussianBlur(mag, (5, 5), 0) / 3.0, 0.0, 1.0)
        motion_avg = float(motion.mean())

        area = float((filled > 0.5).mean())
        if self._area_ema is not None and self._area_ema > 0.05 and motion_avg < 0.3:
            drop = (self._area_ema - area) / self._area_ema
            if drop > 0.30:
                self._hold_frames = max(self._hold_frames, 4)
            self._area_ema = 0.9 * self._area_ema + 0.1 * area
        hold = self._hold_frames > 0
        if hold:
            self._hold_frames -= 1

        conf = np.abs(filled - 0.5) * 2.0
        base_p = np.clip(0.45 + (0.5 - conf) * 1.4, 0.03, 0.9)
        if hold:
            # Bugfix: to actually HOLD the mask during a dropout, we must keep 
            # 100% of the prior. If we blend 0.9 prior and 0.1 of a dropped mask, 
            # it decays to 0 and the background leaks through.
            self._smooth_mask = prior.astype(np.float64)
        else:
            p = base_p * (1.0 - 0.85 * motion) + 0.03 * motion
            self._smooth_mask = (1 - p) * filled.astype(np.float64) + p * prior.astype(np.float64)
            
        self._prev_gray_small = cv2.resize(self._frame_gray, (sw, sh))
        return self._upscale(self._smooth_mask, h, w)

    @staticmethod
    def _upscale(mask, h, w):
        up = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.GaussianBlur(up, (5, 5), 1.0).astype(np.float32)

    def run_camera(self, camera_index=0, backend="unitycapture", benchmark=False):
        import pyvirtualcam

        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            print("Error: Cannot open camera")
            return

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if w == 0: w = 1280
        if h == 0: h = 720
        frame_w, frame_h = w, h

        print("Controls: q=quit  n=next bg  p=prev bg  s=save")

        try:
            cam = pyvirtualcam.Camera(width=frame_w, height=frame_h, fps=30, backend=backend)
        except RuntimeError:
            cam = pyvirtualcam.Camera(width=frame_w, height=frame_h, fps=30)
        print(f"Virtual camera: {cam.device}")

        log = None
        if benchmark:
            log = open("bg_leakage_log.csv", "w")
            log.write("frame,area,area_delta,hold,mean_conf\n")
            prev_area = None

        try:
            frame_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame.shape[1] != frame_w or frame.shape[0] != frame_h:
                    frame = cv2.resize(frame, (frame_w, frame_h))

                output, mask = self.process_frame(frame)

                if benchmark and log is not None:
                    area = float((mask > 0.5).mean())
                    delta = 0.0 if prev_area is None else abs(area - prev_area)
                    conf = float(np.abs(mask - 0.5).mean() * 2.0)
                    log.write(f"{frame_idx},{area:.6f},{delta:.6f},{self._hold_frames},{conf:.4f}\n")
                    prev_area = area
                    frame_idx += 1

                preview = np.hstack((frame, output))
                preview = cv2.resize(preview, (1280, 360))
                cv2.imshow("Original | Virtual Background", preview)

                cam.send(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
                cam.sleep_until_next_frame()

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('n'):
                    self.next_background()
                elif key == ord('p'):
                    self.prev_background()
                elif key == ord('s'):
                    cv2.imwrite(f"frame_{self.bg_index}.jpg", output)
                    print(f"Saved frame_{self.bg_index}.jpg")
        finally:
            cam.close()
            if log is not None:
                log.close()

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    camera = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    backend = sys.argv[2] if len(sys.argv) > 2 else "unitycapture"
    benchmark = "--benchmark" in sys.argv
    bg_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backgrounds")
    vb = VirtualBackground(bg_dir)
    vb.run_camera(camera_index=camera, backend=backend, benchmark=benchmark)
