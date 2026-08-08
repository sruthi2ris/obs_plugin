import cv2
import numpy as np
import mediapipe as mp
import pyvirtualcam

mp_seg = mp.solutions.selfie_segmentation
seg = mp_seg.SelfieSegmentation(model_selection=0)

print("Available cameras:")
for i in range(10):
    c = cv2.VideoCapture(i)
    if c.isOpened():
        ret, f = c.read()
        if ret:
            print(f"  Camera {i}: {f.shape[1]}x{f.shape[0]}")
        c.release()

camera_index = 0

cap = cv2.VideoCapture(camera_index)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
if w == 0: w = 1280
if h == 0: h = 720

print(f"Using camera {camera_index} at {w}x{h}")

bg = cv2.imread("backgrounds/night_cloud.jpg")
if bg is not None:
    bg = cv2.resize(bg, (w, h))

print("Press Q to quit.")

with pyvirtualcam.Camera(width=w, height=h, fps=30, backend="unitycapture") as cam:
    print(f"Virtual cam: {cam.device}")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("No frame!")
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = seg.process(rgb)
        mask = result.segmentation_mask

        mask_3ch = np.stack((mask,), axis=-1) > 0.5

        if bg is not None:
            output = np.where(mask_3ch, frame, bg).astype(np.uint8)
        else:
            output = frame

        cv2.imshow("Virtual Background (press Q to quit)", output)
        cam.send(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
        cam.sleep_until_next_frame()

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
