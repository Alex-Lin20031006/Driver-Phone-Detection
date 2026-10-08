"""Historical capstone implementation retained for comparison.
Prefer the documented package commands for configurable paths and safer execution.
The original path assumptions and import-time behavior remain here.
"""
import os
import cv2
import random
import matplotlib.pyplot as plt
from ultralytics import YOLO
from roboflow import Roboflow
import pandas as pd


def plot_combined_loss(results_csv_path="runs/detect/train/results.csv"):
    """Plot combined training/validation loss curves after training."""
    if not os.path.exists(results_csv_path):
        print(f"[ERROR] Could not find {results_csv_path}")
        return

    df = pd.read_csv(results_csv_path)
    df.columns = df.columns.str.strip()  # remove extra spaces in headers

    plt.figure(figsize=(10, 6))
    plt.plot(df['epoch'], df['train/box_loss'], label='train/box_loss', linewidth=2)
    plt.plot(df['epoch'], df['train/cls_loss'], label='train/cls_loss', linewidth=2)
    plt.plot(df['epoch'], df['train/dfl_loss'], label='train/dfl_loss', linewidth=2)
    plt.plot(df['epoch'], df['val/box_loss'], label='val/box_loss', linestyle='--')
    plt.plot(df['epoch'], df['val/cls_loss'], label='val/cls_loss', linestyle='--')
    plt.plot(df['epoch'], df['val/dfl_loss'], label='val/dfl_loss', linestyle='--')

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("YOLOv8 Training & Validation Loss (Combined)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    output_path = "loss_combined_plot.png"
    plt.savefig(output_path, dpi=300)
    plt.show()
    print(f"[INFO] Loss plot saved to {output_path}")


def train_model(force_retrain=False):
    """Train YOLOv8 model or load existing one."""
    model_path = os.path.join("runs", "detect", "train", "weights", "best.pt")

    if os.path.exists(model_path) and not force_retrain:
        print("[INFO] Found trained model. Skipping training.")
        return YOLO(model_path)

    print("[INFO] Starting YOLOv8 model training...")

    # Download dataset via Roboflow
    rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
    project = rf.workspace("test-khc5f").project("cellphone-detector-drivers-2-fjxu3")
    version = project.version(3)
    dataset = version.download("yolov8")

    # Historical mismatch: this path is not derived from dataset.location.
    # The maintained training API accepts the actual local data.yaml path.
    project_dir = os.path.join(os.getcwd(), "cellphone-detector-drivers-6")
    yaml_path = os.path.join(project_dir, "data.yaml")

    # Build and train model
    model = YOLO("yolov8m.pt")
    model.train(
        data=yaml_path,
        epochs=100,
        imgsz=640,
        batch=32,
        patience=25,
        lr0=0.001,
        weight_decay=0.0001,
        optimizer='AdamW',
        device=0
    )

    print(f"[INFO] Training complete. Model saved to: {model_path}")

    # Plot loss after training
    plot_combined_loss()

    return model


if __name__ == "__main__":
    # Force retraining each time this script runs
    train_model(force_retrain=True)
