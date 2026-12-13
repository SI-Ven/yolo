from ultralytics import YOLO

# Load model
model = YOLO("yolo26s.pt")

# Calculate parameters
total_params = sum(p.numel() for p in model.model.parameters())
trainable_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)

print("\n" + "=" * 70)
print("                YOLOv8 MODEL SUMMARY")
print("=" * 70)

print(f"Model File          : yolov8x.pt")
print(f"Dataset             : COCO")
print(f"Number of Classes   : {len(model.names)}")
print(f"Total Parameters    : {total_params:,}")
print(f"Trainable Parameters: {trainable_params:,}")

print("=" * 70)
print("CLASS LIST")
print("=" * 70)

for idx, name in model.names.items():
    print(f"[{idx:02d}] {name}")

print("=" * 70)
print("44. Loun SIven")