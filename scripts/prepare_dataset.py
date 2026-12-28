from pathlib import Path
import shutil
import csv

SOURCE_DIR = Path(r"D:\archive\Downloads\dataset\split_dataset")
PROJECT_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_DIR / "data" / "raw"
SPLITS_DIR = PROJECT_DIR / "data" / "splits"

CLASS_NAMES = [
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


def prepare_split(split_name):
    image_dir = SOURCE_DIR / split_name / "images"
    label_dir = SOURCE_DIR / split_name / "labels"

    if not image_dir.exists() or not label_dir.exists():
        raise FileNotFoundError(
            f"Missing images or labels for {split_name}"
        )

    rows = []

    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in {
            ".jpg", ".jpeg", ".png"
        }:
            continue

        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            raise FileNotFoundError(
                f"Missing label: {label_path}"
            )

        lines = [
            line.strip()
            for line in label_path.read_text(
                encoding="utf-8-sig"
            ).splitlines()
            if line.strip()
        ]

        if len(lines) != 1:
            raise ValueError(
                f"Expected exactly 1 bounding box: {label_path}"
            )

        parts = lines[0].split()

        if len(parts) != 5:
            raise ValueError(f"Invalid YOLO label: {label_path}")

        class_id = int(parts[0])

        if not 0 <= class_id < len(CLASS_NAMES):
            raise ValueError(f"Invalid class ID: {label_path}")

        # Kiểm tra bbox YOLO
        bbox = [float(value) for value in parts[1:]]
        if not all(0 <= value <= 1 for value in bbox):
            raise ValueError(f"Invalid bounding box: {label_path}")

        # Giữ tên ảnh gốc để tránh trùng tên
        destination = RAW_DIR / image_path.name
        shutil.copy2(image_path, destination)

        rows.append({
            "filepath": f"data/raw/{image_path.name}",
            "label": CLASS_NAMES[class_id],
            "source": "kaggle",
        })

    return rows


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    for split_name in ["train", "val", "test"]:
        rows = prepare_split(split_name)

        output_path = SPLITS_DIR / f"{split_name}.csv"

        with output_path.open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["filepath", "label", "source"],
            )
            writer.writeheader()
            writer.writerows(rows)

        print(f"{split_name}: {len(rows)} images")
        print(f"Saved: {output_path}")

    print("Dataset preparation completed.")


if __name__ == "__main__":
    main()