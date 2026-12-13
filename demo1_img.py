from ultralytics import YOLO

# model = YOLO("yolo26n.pt")
model = YOLO("yolo26s-seg.pt")

# resluts = model("assets/meeting.jpg", save=True)
resluts = model("video_record_for_yolo_Loun_Siven_44.mp4", save=True)