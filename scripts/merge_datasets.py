
from pathlib import Path
import hashlib
from itertools import combinations

import imagehash
import pandas as pd
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "data" / "raw"
SPLITS_DIR = PROJECT_DIR / "data" / "splits"

CLASSES = [
    "1000", "2000", "5000", "10000", "20000",
    "50000", "100000", "200000", "500000",
]

SEED = 42
PHASH_THRESHOLD = 2
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class UnionFind:
    def __init__(self, size):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        root_a = self.find(a)
        root_b = self.find(b)

        if root_a == root_b:
            return

        if self.rank[root_a] < self.rank[root_b]:
            root_a, root_b = root_b, root_a

        self.parent[root_b] = root_a

        if self.rank[root_a] == self.rank[root_b]:
            self.rank[root_a] += 1


def load_images():
    rows = []
    exact_hashes = {}

    for path in sorted(RAW_DIR.iterdir()):
        if not path.is_file():
            continue

        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        name = path.stem

        if name.startswith("B_"):
            parts = name[2:].split("_")
            source = "dataset_b"
        else:
            parts = name.split("_")
            source = "kaggle"

        if len(parts) < 2:
            raise ValueError(f"Cannot determine label: {path.name}")

        try:
            label = str(int(parts[0]))
        except ValueError:
            raise ValueError(f"Invalid label: {path.name}")

        if label not in CLASSES:
            raise ValueError(f"Invalid label: {path.name}")

        digest = sha256(path)

        if digest in exact_hashes:
            raise ValueError(
                f"Exact duplicate: {path.name} "
                f"and {exact_hashes[digest]}"
            )

        exact_hashes[digest] = path.name

        rows.append({
            "filepath": f"data/raw/{path.name}",
            "label": label,
            "source": source,
            "absolute_path": path,
        })

    df = pd.DataFrame(rows)

    if df.empty:
        raise ValueError("No images found.")

    if set(df["label"]) != set(CLASSES):
        raise ValueError("Dataset does not contain exactly 9 classes.")

    if df["filepath"].duplicated().any():
        raise ValueError("Duplicate file paths found.")

    return df


def build_duplicate_groups(df):
    paths = df["absolute_path"].tolist()
    labels = df["label"].tolist()

    hashes = []

    print(f"\nCalculating pHash for {len(paths)} images...")

    for i, path in enumerate(paths):
        with Image.open(path) as image:
            hashes.append(imagehash.phash(image.convert("RGB")))

        if (i + 1) % 500 == 0:
            print(f"Processed {i + 1}/{len(paths)} images")

    uf = UnionFind(len(paths))

    print("\nFinding near-duplicate pairs...")

    for i, j in combinations(range(len(paths)), 2):
        distance = hashes[i] - hashes[j]

        if distance <= PHASH_THRESHOLD:
            uf.union(i, j)

    components = {}

    for i in range(len(paths)):
        root = uf.find(i)
        components.setdefault(root, []).append(i)

    groups = list(components.values())

    # A connected group must not contain different currency labels.
    for group in groups:
        group_labels = {labels[i] for i in group}

        if len(group_labels) > 1:
            files = [str(paths[i]) for i in group]
            raise ValueError(
                "Near-duplicate group contains different labels. "
                "Review these images manually:\n" + "\n".join(files)
            )

    print(f"Found {len(groups)} duplicate groups.")
    print(f"Images belonging to multi-image groups: "
          f"{sum(len(g) for g in groups if len(g) > 1)}")

    return groups


def assign_groups(df, groups):
    # Keep all images from a duplicate group in one split.
    groups_by_label = {label: [] for label in CLASSES}

    for group in groups:
        label = df.iloc[group[0]]["label"]
        groups_by_label[label].append(group)

    assignments = {
        "train": [],
        "val": [],
        "test": [],
    }

    for label in CLASSES:
        label_groups = groups_by_label[label]

        if len(label_groups) < 3:
            raise ValueError(
                f"Class {label} has fewer than 3 independent groups."
            )

        # Place larger groups first to reduce allocation imbalance.
        label_groups = sorted(
            label_groups,
            key=lambda group: (-len(group), min(group))
        )

        total_images = sum(len(group) for group in label_groups)

        targets = {
            split: total_images * ratio
            for split, ratio in RATIOS.items()
        }

        counts = {split: 0 for split in RATIOS}

        for group in label_groups:
            # Choose the split with the largest relative remaining deficit.
            chosen_split = max(
                RATIOS,
                key=lambda split: (
                    (targets[split] - counts[split]) / targets[split],
                    targets[split] - counts[split],
                )
            )

            assignments[chosen_split].extend(group)
            counts[chosen_split] += len(group)

        if any(counts[split] == 0 for split in RATIOS):
            raise ValueError(
                f"Class {label} is missing from one or more splits."
            )

        print(
            f"Class {label}: "
            f"train={counts['train']}, "
            f"val={counts['val']}, "
            f"test={counts['test']}"
        )

    return assignments


def main():
    df = load_images()

    print("Total images:", len(df))
    print("\nImages by class and source:")
    print(df.groupby(["label", "source"]).size().unstack(fill_value=0))

    groups = build_duplicate_groups(df)
    assignments = assign_groups(df, groups)

    split_frames = {}

    for split, indices in assignments.items():
        split_df = df.iloc[indices][
            ["filepath", "label", "source"]
        ].copy()

        split_df = split_df.sort_values("filepath").reset_index(drop=True)
        split_frames[split] = split_df

    # Verify that every image appears exactly once.
    all_paths = []

    for split_df in split_frames.values():
        all_paths.extend(split_df["filepath"].tolist())

    if len(all_paths) != len(df):
        raise ValueError("Image count changed during splitting.")

    if len(set(all_paths)) != len(df):
        raise ValueError("Duplicate or missing image assignments.")

    # Verify no duplicate group crosses split boundaries.
    index_to_split = {}

    for split, indices in assignments.items():
        for index in indices:
            index_to_split[index] = split

    for group in groups:
        group_splits = {index_to_split[i] for i in group}

        if len(group_splits) != 1:
            raise ValueError("Near-duplicate group leakage detected.")

    # Write CSV files only after all checks pass.
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    for split, split_df in split_frames.items():
        output = SPLITS_DIR / f"{split}.csv"
        split_df.to_csv(output, index=False, encoding="utf-8")

        print(f"\n{split}: {len(split_df)} images -> {output}")

    print("\nFinal class distribution:")
    for split, split_df in split_frames.items():
        print(f"\n{split}:")
        print(split_df["label"].value_counts().sort_index())

    print("\nDataset grouped split completed successfully.")


if __name__ == "__main__":
    main()
