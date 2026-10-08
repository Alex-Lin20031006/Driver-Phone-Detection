"""Historical capstone implementation retained for comparison.
Prefer the documented package commands for configurable paths and safer execution.
The original path assumptions and import-time behavior remain here.
"""
# model_practice.py
import os
import cv2
import random
import matplotlib.pyplot as plt
from ultralytics import YOLO
from Lab_main import train_model

# Load the trained model (do NOT retrain)
model = train_model(force_retrain=False)

# Predict on test images
test_images_dir = os.path.join("cellphone-detector-drivers-6", "test", "images")
results = model.predict(source=test_images_dir, save=True)

# Display first 5 prediction results
predict_dir = os.path.join("runs", "detect", "predict")
files = sorted(os.listdir(predict_dir))

for file in files[:5]:
    img_path = os.path.join(predict_dir, file)
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.imshow(img)
    plt.title(file)
    plt.axis("off")
    plt.show()

# Video detection
video_path = "dataset1.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Cannot open the video! Check path.")
    exit()

# Assign random colors for each class
colors = {i: [random.randint(0, 255) for _ in range(3)] for i in range(len(model.names))}
frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    # This historical shortcut can miss brief appearances; the new engine
    # processes every decoded frame instead.
    if frame_count % 10 != 0:
        continue  # speed up

    results = model(frame)

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label = model.names[cls_id]
        color = colors[cls_id]

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f'{label} {conf:.2f}', (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("YOLOv8 Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()