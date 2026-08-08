import cv2
import numpy as np
import mediapipe as mp
import time

def main():
    # Create a synthetic image of a "person" (just a circle and rectangle) 
    # to see if the mask changes over time when fed identical frames.
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[:] = (200, 200, 200) # grey background
    cv2.circle(img, (320, 150), 80, (50, 50, 200), -1) # "head"
    cv2.rectangle(img, (200, 250), (440, 480), (50, 200, 50), -1) # "body"
    
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
    
    initial_mask = None
    for i in range(100):
        # We must clone because mediapipe might modify or hold refs
        rgb_copy = rgb.copy()
        result = seg.process(rgb_copy)
        mask = result.segmentation_mask
        
        if initial_mask is None:
            initial_mask = mask.copy()
            print(f"Initial mask mean: {np.mean(initial_mask):.6f}")
        else:
            diff = np.abs(mask - initial_mask)
            max_diff = np.max(diff)
            if max_diff > 0:
                print(f"Frame {i}: Mask changed! Max diff = {max_diff:.6f}, Mean diff = {np.mean(diff):.6f}")
                return

    print("Success: Mask is perfectly identical for 100 static frames.")

if __name__ == "__main__":
    main()
