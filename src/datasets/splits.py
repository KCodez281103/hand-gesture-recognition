import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from src.config import (
    DATASET_MANIFEST_PATH,
    RANDOM_SEED,
    SPLITS_PATH,
    TRAIN_RATIO,
    VAL_RATIO,
)
from src.utils.reporting import class_distribution_table


def read_manifest(path: Path = DATASET_MANIFEST_PATH) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def stratified_split_rows(
    rows: list[dict[str, str]],
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    seed: int = RANDOM_SEED,
) -> list[dict[str, str]]:
    by_class: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_class[row["class_name"]].append(row)

    rng = random.Random(seed)
    split_rows: list[dict[str, str]] = []

    for class_rows in by_class.values():
        shuffled = class_rows[:]
        rng.shuffle(shuffled)

        train_count = round(len(shuffled) * train_ratio)
        val_count = round(len(shuffled) * val_ratio)

        for index, row in enumerate(shuffled):
            if index < train_count:
                split = "train"
            elif index < train_count + val_count:
                split = "val"
            else:
                split = "test"
            split_rows.append({**row, "split": split})

    return sorted(split_rows, key=lambda row: (row["split"], row["class_name"], row["path"]))


def write_splits(
    manifest_path: Path = DATASET_MANIFEST_PATH,
    output_path: Path = SPLITS_PATH,
    seed: int = RANDOM_SEED,
) -> list[dict[str, str]]:
    rows = read_manifest(manifest_path)
    split_rows = stratified_split_rows(rows, seed=seed)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["path", "label", "class_name", "width", "height", "split"],
        )
        writer.writeheader()
        writer.writerows(split_rows)

    return split_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Create stratified train/val/test splits.")
    parser.add_argument("--manifest", type=Path, default=DATASET_MANIFEST_PATH)
    parser.add_argument("--output", type=Path, default=SPLITS_PATH)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    split_rows = write_splits(
        manifest_path=args.manifest,
        output_path=args.output,
        seed=args.seed,
    )
    print(f"Wrote {len(split_rows)} split rows to {args.output}")
    print()
    print(class_distribution_table(split_rows))


if __name__ == "__main__":
    main()
