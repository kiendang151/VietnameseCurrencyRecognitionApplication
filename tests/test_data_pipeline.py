
from pathlib import Path

import pandas as pd
import torch

from src.data.dataset import CurrencyDataset
from src.data.transforms import get_eval_transforms



def test_split_csv_counts():
    expected_total = 2621
    expected_splits = {
        "train": 1831,
        "val": 395,
        "test": 395,
    }

    total = 0

    for split, count in expected_splits.items():
        csv_path = Path("data/splits") / f"{split}.csv"
        df = pd.read_csv(csv_path)

        assert len(df) == count
        assert set(df.columns) == {"filepath", "label", "source"}

        total += len(df)

    assert total == expected_total



def test_split_images_exist():
    for split in ["train", "val", "test"]:
        df = pd.read_csv(f"data/splits/{split}.csv")

        for filepath in df["filepath"]:
            assert Path(filepath).is_file(), filepath


def test_all_classes_present():
    expected_classes = {
        "1000", "2000", "5000", "10000", "20000",
        "50000", "100000", "200000", "500000",
    }

    for split in ["train", "val", "test"]:
        df = pd.read_csv(f"data/splits/{split}.csv")
        assert set(df["label"].astype(str)) == expected_classes


def test_currency_dataset_sample():
    dataset = CurrencyDataset(
        "data/splits/train.csv",
        transform=get_eval_transforms(224),
    )

    image, label = dataset[0]

    assert isinstance(image, torch.Tensor)
    assert image.shape == (3, 224, 224)
    assert image.dtype == torch.float32
    assert isinstance(label, int)
    assert 0 <= label <= 8


def test_both_data_sources_present():
    df = pd.read_csv("data/splits/train.csv")

    assert "kaggle" in set(df["source"])
    assert "dataset_b" in set(df["source"])
