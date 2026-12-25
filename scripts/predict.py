"""[B] Script dòng lệnh (CLI) dự đoán mệnh giá tiền Việt Nam từ một ảnh.

Ví dụ chạy:
    python scripts/predict.py --image path/to/note.jpg --weights models/best_model.pt
    python scripts/predict.py --image path/to/note.jpg --weights models/best_model.pt --tta
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Đảm bảo import được package `src` dù chạy trực tiếp `python scripts/predict.py`
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.inference.predictor import Predictor  # noqa: E402


def format_vnd(label: str) -> str:
    try:
        return f"{int(label):,} VNĐ".replace(",", ".")
    except (ValueError, TypeError):
        return str(label)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dự đoán mệnh giá tiền Việt Nam từ ảnh bằng checkpoint PyTorch."
    )
    parser.add_argument("--image", type=str, required=True, help="Đường dẫn tới file ảnh tờ tiền")
    parser.add_argument("--weights", type=str, required=True, help="Đường dẫn tới file checkpoint")
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Thiết bị suy luận: cpu hoặc cuda (mặc định: cpu)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.6,
        help="Ngưỡng độ tin cậy tối thiểu để không báo 'Không chắc chắn' (mặc định: 0.6)",
    )
    parser.add_argument(
        "--tta",
        action="store_true",
        help="Bật Test-Time Augmentation (trung bình dự đoán ở góc xoay 0° và 180°)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)

    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Không tìm thấy ảnh đầu vào: {image_path}")

    predictor = Predictor(
        weights_path=args.weights,
        device=args.device,
        reject_threshold=args.threshold,
        use_tta=args.tta,
    )
    result = predictor.predict(image_path)

    print("=" * 48)
    print(f"Ảnh đầu vào : {image_path}")
    print(f"Mô hình     : {predictor.model_name} (img_size={predictor.img_size}, TTA={args.tta})")
    if result["is_uncertain"]:
        print(
            f"Kết quả     : KHÔNG CHẮC CHẮN "
            f"(gợi ý: {format_vnd(result['label'])} - {result['confidence'] * 100:.2f}%)"
        )
    else:
        print(
            f"Kết quả     : {format_vnd(result['label'])} "
            f"(độ tin cậy: {result['confidence'] * 100:.2f}%)"
        )
    print("-" * 48)
    print("Top-3 mệnh giá dự đoán:")
    for rank, (label, prob) in enumerate(result["top3"], start=1):
        print(f"  {rank}. {format_vnd(label):>14} : {prob * 100:6.2f}%")
    print("=" * 48)
    return result


if __name__ == "__main__":
    main()
