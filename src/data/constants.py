"""Hằng số dùng chung cho toàn dự án. Chỉ sửa qua PR riêng."""

CLASSES = [
    "1000",
    "2000",
    "5000",
    "10000",
    "20000",
    "50000",
    "100000",
    "200000",
    "500000",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)

# Các cặp mệnh giá dễ nhầm lẫn (dùng cho phân tích lỗi / model chuyên gia)
HARD_PAIRS = [("20000", "500000"), ("10000", "200000"), ("1000", "2000"), ("2000", "5000")]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
