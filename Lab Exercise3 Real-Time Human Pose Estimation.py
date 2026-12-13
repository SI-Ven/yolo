"""
Lab Exercise: Real-Time Human Pose Estimation

Features:
1. Live webcam capture
2. Human pose estimation
3. Body keypoint visualization
4. Skeleton visualization
5. Person counting
6. FPS display
7. Press Q to quit

Requirements:
pip install ultralytics opencv-python
"""

import cv2
import time
from ultralytics import YOLO

# --------------------------------------------------
# Load YOLO Pose Model
# --------------------------------------------------
model = YOLO("yolo26n-pose.pt")

# --------------------------------------------------
# Open Webcam
# --------------------------------------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# --------------------------------------------------
# FPS Variables
# --------------------------------------------------
prev_time = time.time()

# --------------------------------------------------
# Main Loop
# --------------------------------------------------
while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera Error")
        break

    # --------------------------------------------------
    # Run Pose Detection
    # --------------------------------------------------
    results = model.predict(
        frame,
        conf=0.5,
        verbose=False
    )

    # --------------------------------------------------
    # Draw Pose Results
    # --------------------------------------------------
    annotated_frame = results[0].plot()

    # --------------------------------------------------
    # Count Persons
    # --------------------------------------------------
    person_count = len(results[0].boxes)

    # --------------------------------------------------
    # FPS Calculation
    # --------------------------------------------------
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    # --------------------------------------------------
    # Display Information
    # --------------------------------------------------
    cv2.putText(
        annotated_frame,
        f"Persons: {person_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.1f}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # --------------------------------------------------
    # Show Window
    # --------------------------------------------------
    cv2.imshow("YOLO26 Pose Estimation", annotated_frame)

    key = cv2.waitKey(1)

    if key == ord('q'):
        break

# --------------------------------------------------
# Cleanup
# --------------------------------------------------
cap.release()
cv2.destroyAllWindows()