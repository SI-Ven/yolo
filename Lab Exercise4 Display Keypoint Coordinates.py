import cv2
from ultralytics import YOLO

model = YOLO("yolo26n-pose.pt")

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, conf=0.5)

    annotated = results[0].plot()

    if results[0].keypoints is not None:

        for person in results[0].keypoints.xy:

            # COCO Keypoint Index 0 = Nose
            nose_x = int(person[0][0])
            nose_y = int(person[0][1])

            cv2.circle(
                annotated,
                (nose_x, nose_y),
                8,
                (0, 0, 255),
                -1
            )

            cv2.putText(
                annotated,
                f"Nose ({nose_x},{nose_y})",
                (nose_x + 10, nose_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

    cv2.imshow("Pose Keypoints", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()