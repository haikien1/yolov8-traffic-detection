"""
Fine-tune YOLOv8 cho bài toán object detection giao thông (5 class:
bus, car, motorbike, pedestrian, truck).

Ví dụ chạy:
    python scripts/train.py --data data/data.yaml --model yolov8n.pt \
        --epochs 100 --imgsz 640 --batch 16 --name traffic_yolov8
"""
import argparse
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8 - Traffic Detection")
    parser.add_argument("--data", type=str, default="data/data.yaml",
                         help="Đường dẫn tới file data.yaml")
    parser.add_argument("--model", type=str, default="yolov8n.pt",
                         help="Checkpoint gốc: yolov8n/s/m/l/x.pt hoặc weights .pt tự có")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="0",
                         help="'0' cho GPU đầu tiên, 'cpu' nếu không có GPU")
    parser.add_argument("--patience", type=int, default=30,
                         help="Số epoch chờ trước khi early-stopping nếu không cải thiện")
    parser.add_argument("--project", type=str, default="runs/detect")
    parser.add_argument("--name", type=str, default="traffic_yolov8")
    parser.add_argument("--resume", action="store_true",
                         help="Resume training từ checkpoint gần nhất")
    return parser.parse_args()


def main():
    args = parse_args()

    model = YOLO(args.model)

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        patience=args.patience,
        project=args.project,
        name=args.name,
        resume=args.resume,
        plots=True,
    )

    # Validate sau khi train xong
    metrics = model.val()
    print("mAP50-95:", metrics.box.map)
    print("mAP50   :", metrics.box.map50)


if __name__ == "__main__":
    main()
