import cv2
import numpy as np

# Create two frames with strong random noise (simulate cheap webcam)
np.random.seed(0)
base = np.full((720, 1280), 128, dtype=np.float32)

frame1 = np.clip(base + np.random.normal(0, 10, base.shape), 0, 255).astype(np.uint8)
frame2 = np.clip(base + np.random.normal(0, 10, base.shape), 0, 255).astype(np.uint8)

# Old logic
diff1 = cv2.absdiff(frame1, frame2)
_, m1 = cv2.threshold(diff1, 12, 1, cv2.THRESH_BINARY)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
m1_dilated = cv2.dilate(m1, kernel, iterations=1)
print(f"Old logic motion coverage: {np.mean(m1_dilated)*100:.2f}%")

# New logic
blur1 = cv2.GaussianBlur(frame1, (21, 21), 0)
blur2 = cv2.GaussianBlur(frame2, (21, 21), 0)
diff2 = cv2.absdiff(blur1, blur2)
_, m2 = cv2.threshold(diff2, 10, 1, cv2.THRESH_BINARY)
m2_dilated = cv2.dilate(m2, kernel, iterations=1)
print(f"New logic motion coverage: {np.mean(m2_dilated)*100:.2f}%")

# Erode logic
blur3 = cv2.GaussianBlur(frame1, (7, 7), 0)
blur4 = cv2.GaussianBlur(frame2, (7, 7), 0)
diff3 = cv2.absdiff(blur3, blur4)
_, m3 = cv2.threshold(diff3, 10, 1, cv2.THRESH_BINARY)
# Erode BEFORE dilating to kill isolated noise blocks
kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
m3_eroded = cv2.erode(m3, kernel_erode, iterations=1)
m3_dilated = cv2.dilate(m3_eroded, kernel, iterations=1)
print(f"Erode logic motion coverage: {np.mean(m3_dilated)*100:.2f}%")
