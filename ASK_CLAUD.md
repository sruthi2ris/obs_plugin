# Prompt for Claude

I have a Python + OBS virtual background app (Windows, CPU-only, no CUDA) using MediaPipe SelfieSegmentation + pyvirtualcam (UnityCapture backend). The composited output to OBS shows **temporal background leakage during subject movement** — the real background intermittently flashes through where the person is, because the segmentation mask momentarily fails/collapses when the person moves fast.

I've implemented: confidence thresholding (>0.45), controlled mask erosion (5x5 on low-res), temporal EMA stabilization, per-pixel motion-aware blending (frame-diff driven weights), and a "dropout-hold" that freezes on the last confident mask for 4 frames when person-area collapses >30%.

Here is the current `virtual_bg.py`:

```python
import cv2
import numpy as np
import mediapipe as mp
import os
import sys


class VirtualBackground:
    def __init__(self, background_dir="backgrounds"):
        self.segmentor = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0)
        self._smooth_mask = None
        self._prev_bin = None
        self._prev_gray = None
        self._area_ema = None
        self._hold_frames = 0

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
        self._prev_gray = getattr(self, "_frame_gray", None)
        self._frame_gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0,
                                      (frame.shape[1], frame.shape[0]))
        mask = self.segmentor.process(rgb).segmentation_mask
        mask = self._refine_mask(mask, frame.shape)

        bg = self.get_current_bg(frame.shape)
        alpha = np.stack(((mask * 255).astype(np.uint8),) * 3, axis=-1)
        inv_alpha = 255 - alpha
        output = cv2.add(cv2.multiply(frame, alpha, scale=1 / 255, dtype=cv2.CV_8U),
                         cv2.multiply(bg, inv_alpha, scale=1 / 255, dtype=cv2.CV_8U))
        return output, mask

    def _refine_mask(self, mask, shape):
        h, w = shape[:2]
        small = cv2.resize(mask, (w // 4, h // 4))
        small = cv2.GaussianBlur(small, (5, 5), 0)

        _, bin = cv2.threshold(small, 0.45, 1.0, cv2.THRESH_BINARY)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        closed = cv2.morphologyEx(bin, cv2.MORPH_CLOSE, k, iterations=1)

        filled = np.maximum(closed, small)
        filled = cv2.erode(filled, k, iterations=1)
        refined = cv2.resize(filled.astype(np.float32), (w, h),
                             interpolation=cv2.INTER_LINEAR)
        refined = cv2.GaussianBlur(refined, (9, 9), 1.5)

        if self._smooth_mask is None:
            self._smooth_mask = refined.astype(np.float64)
            self._area_ema = float((refined > 0.5).mean())
        else:
            area = float((refined > 0.5).mean())
            if self._area_ema is not None and self._area_ema > 0.05:
                drop = (self._area_ema - area) / self._area_ema
                if drop > 0.30:
                    self._hold_frames = max(self._hold_frames, 4)
                self._area_ema = 0.9 * self._area_ema + 0.1 * area
            hold = self._hold_frames > 0
            if hold:
                self._hold_frames -= 1

            base_w = 0.9 if hold else 0.45
            w = base_w * np.ones((h, w), dtype=np.float64)
            if self._prev_gray is not None:
                diff = np.abs(self._frame_gray - self._prev_gray)
                diff = cv2.GaussianBlur(diff, (13, 13), 0)
                if not hold:
                    w = np.clip(base_w * (1 - diff * 3.0), 0.03, base_w)
            self._smooth_mask = (1 - w) * refined.astype(np.float64) + w * self._smooth_mask
        return self._smooth_mask.astype(np.float32)

    def run_camera(self, camera_index=0, backend="unitycapture"):
        import pyvirtualcam

        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            print("Error: Cannot open camera")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        frame_w, frame_h = 1280, 720

        print("Controls: q=quit  n=next bg  p=prev bg  s=save")

        try:
            cam = pyvirtualcam.Camera(width=frame_w, height=frame_h, fps=30, backend=backend)
        except RuntimeError:
            cam = pyvirtualcam.Camera(width=frame_w, height=frame_h, fps=30)
        print(f"Virtual camera: {cam.device}")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame.shape[1] != frame_w or frame.shape[0] != frame_h:
                    frame = cv2.resize(frame, (frame_w, frame_h))

                output, mask = self.process_frame(frame)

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

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    camera = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    backend = sys.argv[2] if len(sys.argv) > 2 else "unitycapture"
    bg_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backgrounds")
    vb = VirtualBackground(bg_dir)
    vb.run_camera(camera_index=camera, backend=backend)
```

**Questions:**
1. Is the dropout-hold approach (area-collapse -> freeze 4 frames) the right architecture, or is there a better standard technique (e.g. two-pass temporal filter, Kalman/optical-flow mask propagation)?
2. How can I improve hair/fine-edge retention without a matting model, on CPU?
3. Any concrete improvements to the motion-aware EMA weights (the `w = clip(base*(1 - diff*3), 0.03, base)` formula) to avoid both flicker AND leakage?
4. Best way to measure/benchmark background leakage objectively?
