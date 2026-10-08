"""Historical capstone implementation retained for comparison.
Prefer the documented package commands for configurable paths and safer execution.
The original path assumptions and import-time behavior remain here.
"""
import cv2
import random
import csv
import os
from tkinter import Tk, filedialog, Button, Label
from tkinter import messagebox
from ultralytics import YOLO

def run_detection(video_path):
    """Run the original synchronous GUI inference workflow."""
    # Load the trained YOLOv8 model
    model = YOLO("runs/detect/train/weights/best.pt")
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        messagebox.showerror("Error", f"Cannot open video file: {video_path}")
        return

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Define output video and CSV path
    out_path = "output_detected.mp4"
    csv_path = "detection_log.csv"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    # Assign random colors to each class for bounding box visualization
    colors = {i: [random.randint(0, 255) for _ in range(3)] for i in range(len(model.names))}
    CONFIDENCE_THRESHOLD = 0.7

    # Open CSV file and write header
    with open(csv_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Frame", "Class", "Confidence", "X1", "Y1", "X2", "Y2"])

        frame_id = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Run detection with confidence threshold
            results = model.predict(frame, conf=CONFIDENCE_THRESHOLD)

            for box in results[0].boxes:
                conf = float(box.conf[0])
                if conf < CONFIDENCE_THRESHOLD:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls[0])
                label = model.names[cls_id]
                color = colors[cls_id]

                # Draw bounding box and label
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f'{label} {conf:.2f}', (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

                # Write detection info to CSV
                writer.writerow([frame_id, label, f"{conf:.2f}", x1, y1, x2, y2])

            # Display the result in a window and save to output video
            cv2.imshow("YOLOv8 Detection", frame)
            out.write(frame)
            cv2.setWindowProperty("YOLOv8 Detection", cv2.WND_PROP_TOPMOST, 1)

            frame_id += 1
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    # Clean up resources
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    # Show completion message
    messagebox.showinfo("Detection Complete",
                        f"Detection finished.\nVideo saved to: {out_path}\nCSV saved to: {csv_path}")

def browse_file():
    """Bind the chosen video to the start button."""
    # Open file dialog to select a video file
    file_path = filedialog.askopenfilename(
        title="Select a Video File",
        filetypes=[("Video Files", "*.mp4 *.avi *.mov")]
    )
    if file_path:
        label_path.config(text=file_path)
        btn_start.config(state="normal")
        btn_start.config(command=lambda: run_detection(file_path))

# ---------------- UI Setup ----------------
root = Tk()
root.title("YOLOv8 Detection System")
root.geometry("500x200")

# UI components
label_info = Label(root, text="Please select a video file for detection.", font=("Arial", 14))
label_info.pack(pady=10)

btn_browse = Button(root, text="Browse Video File", command=browse_file, font=("Arial", 12))
btn_browse.pack(pady=5)

label_path = Label(root, text="", wraplength=450)
label_path.pack(pady=5)

btn_start = Button(root, text="Start Detection", state="disabled", font=("Arial", 12))
btn_start.pack(pady=10)

# Run the GUI loop
root.mainloop()
