import cv2
import time
from ultralytics import YOLO

model = YOLO("yolo26s-seg.pt")

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

prev_time = time.time()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, conf=0.5)

    annotated = results[0].plot()

    # Count detected objects
    count = len(results[0].boxes)

    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    cv2.putText(
        annotated,
        f"Objects: {count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    cv2.putText(
        annotated,
        f"FPS: {fps:.1f}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("YOLO26 Segmentation", annotated)

    key = cv2.waitKey(1)

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()