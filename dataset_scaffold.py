from src.config import DATASET_MANIFEST_PATH, SPLITS_PATH
from src.datasets.build_manifest import build_manifest
from src.datasets.splits import write_splits
from src.datasets.transforms import (
    ADVANCED_AUGMENTATION_NOTES,
    NORMALISATION_EXPLANATION,
    get_eval_transform,
    get_train_transform,
)
from src.utils.reporting import class_distribution_table


def main() -> None:
    manifest_rows = build_manifest()
    split_rows = write_splits()

    print(NORMALISATION_EXPLANATION.strip())
    print()
    print(ADVANCED_AUGMENTATION_NOTES.strip())
    print()
    print(f"Wrote manifest: {DATASET_MANIFEST_PATH}")
    print(f"Wrote splits: {SPLITS_PATH}")
    print(f"Number of images: {len(manifest_rows)}")
    print()
    print("Train transform:")
    print(get_train_transform())
    print()
    print("Validation/Test transform:")
    print(get_eval_transform())
    print()
    print("Class distribution:")
    print(class_distribution_table(split_rows))


if __name__ == "__main__":
    main()