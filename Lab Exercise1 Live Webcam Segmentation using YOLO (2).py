"""
Live Webcam Segmentation using YOLO

Features:
1. Real-time webcam capture
2. Instance segmentation
3. Bounding boxes
4. Class labels
5. Confidence scores
6. FPS display
7. Press Q to quit

Requirements:
pip install ultralytics opencv-python
"""

import cv2
import time
from ultralytics import YOLO

# --------------------------------------------------
# Load YOLO Segmentation Model
# --------------------------------------------------
model = YOLO("yolo26s-seg.pt")

# --------------------------------------------------
# Open Webcam
# --------------------------------------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Optional settings
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# --------------------------------------------------
# FPS Calculation
# --------------------------------------------------
prev_time = 0

# --------------------------------------------------
# Main Loop
# --------------------------------------------------
while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to access webcam")
        break

    # ----------------------------------------------
    # YOLO Inference
    # ----------------------------------------------
    results = model.predict(
        source=frame,
        conf=0.5,
        verbose=False
    )

    # ----------------------------------------------
    # Draw Results
    # ----------------------------------------------
    annotated_frame = results[0].plot()

    # ----------------------------------------------
    # FPS Calculation
    # ----------------------------------------------
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.1f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # ----------------------------------------------
    # Display
    # ----------------------------------------------
    cv2.imshow("YOLO Live Segmentation", annotated_frame)

    # Press Q to Quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --------------------------------------------------
# Cleanup
# --------------------------------------------------
cap.release()
cv2.destroyAllWindows()