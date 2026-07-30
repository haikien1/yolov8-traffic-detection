"""
Export model YOLOv8 đã fine-tune sang các định dạng khác (ONNX, TFLite,
TensorRT, CoreML...) để triển khai (deploy).

Ví dụ:
    python scripts/export.py --weights runs/detect/traffic_yolov8/weights/best.pt --format onnx
"""
import argparse
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Export YOLOv8 model")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--format", type=str, default="onnx",
                         help="onnx | torchscript | tflite | engine (TensorRT) | coreml ...")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--half", action="store_true", help="Export FP16")
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.weights)
    path = model.export(format=args.format, imgsz=args.imgsz, half=args.half)
    print("Đã export model tại:", path)


if __name__ == "__main__":
    main()
