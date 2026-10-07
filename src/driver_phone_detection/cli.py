"""Explicit entry points; importing this module never starts training or a GUI."""
import argparse
from pathlib import Path
from .detection import detect, require_file


def parser():
    p = argparse.ArgumentParser(description="Driver phone-use detection capstone")
    commands = p.add_subparsers(dest="command", required=True)
    run = commands.add_parser("detect", help="Process a recorded video")
    run.add_argument("--weights", required=True)
    run.add_argument("--source", required=True)
    run.add_argument("--output", required=True, help="A new output directory")
    run.add_argument("--conf", type=float, default=0.7)
    run.add_argument("--device", default="cpu")
    run.add_argument("--show", action="store_true")
    train = commands.add_parser("train", help="Train from a local YOLO dataset YAML")
    train.add_argument("--data", required=True)
    train.add_argument("--model", default="yolov8m.pt")
    train.add_argument("--epochs", type=int, default=100)
    train.add_argument("--batch", type=int, default=32)
    train.add_argument("--imgsz", type=int, default=640)
    train.add_argument("--patience", type=int, default=25)
    train.add_argument("--device", default="cpu")
    train.add_argument("--project", default="runs/detect")
    train.add_argument("--name", default="train")
    plot = commands.add_parser("plot", help="Plot six training/validation loss series")
    plot.add_argument("--csv", required=True)
    plot.add_argument("--output", default="outputs/loss.png")
    gui = commands.add_parser("gui", help="Select weights and video with Tkinter")
    gui.add_argument("--device", default="cpu")
    return p


def main():
    p = parser()
    a = p.parse_args()
    try:
        if a.command == "detect":
            print(detect(a.weights, a.source, a.output, a.conf, a.device, a.show))
        elif a.command == "train":
            data = require_file(a.data)
            if min(a.epochs, a.batch, a.imgsz) <= 0 or a.patience < 0:
                raise ValueError("epochs, batch and imgsz must be positive; patience >= 0.")
            from ultralytics import YOLO
            model = YOLO(a.model)
            model.train(data=str(data), epochs=a.epochs, batch=a.batch, imgsz=a.imgsz,
                        patience=a.patience, lr0=0.001, weight_decay=0.0001,
                        optimizer="AdamW", device=a.device, project=a.project,
                        name=a.name, exist_ok=False)
            print(f"Training artifacts: {model.trainer.save_dir}")
        elif a.command == "plot":
            from .plotting import plot_loss
            plot_loss(a.csv, a.output)
        else:
            from .gui import launch
            launch(a.device)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        p.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
