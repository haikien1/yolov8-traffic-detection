"""
Chạy inference model YOLOv8 đã fine-tune trên ảnh / video / webcam.

Ví dụ:
    python scripts/infer.py --weights runs/detect/traffic_yolov8/weights/best.pt \
        --source path/to/image_or_video --conf 0.25
"""
import argparse
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Inference YOLOv8 - Traffic Detection")
    parser.add_argument("--weights", type=str, required=True,
                         help="Đường dẫn tới weights .pt đã fine-tune (vd: best.pt)")
    parser.add_argument("--source", type=str, required=True,
                         help="Ảnh/video/thư mục ảnh, hoặc '0' cho webcam")
    parser.add_argument("--conf", type=float, default=0.25, help="Ngưỡng confidence")
    parser.add_argument("--iou", type=float, default=0.45, help="Ngưỡng IoU cho NMS")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--save", action="store_true", default=True,
                         help="Lưu kết quả (ảnh/video có bounding box)")
    parser.add_argument("--project", type=str, default="runs/detect")
    parser.add_argument("--name", type=str, default="predict")
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.weights)

    source = 0 if args.source == "0" else args.source

    results = model.predict(
        source=source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        save=args.save,
        project=args.project,
        name=args.name,
    )

    # In ra số lượng object detect được theo từng class cho ảnh đầu tiên (nếu có)
    if results:
        r = results[0]
        names = r.names
        counts = {}
        for c in r.boxes.cls.tolist():
            cls_name = names[int(c)]
            counts[cls_name] = counts.get(cls_name, 0) + 1
        print("Số lượng object phát hiện:", counts)


if __name__ == "__main__":
    main()
