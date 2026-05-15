from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.config import BATCH_SIZE, NUM_WORKERS, RANDOM_SEED, SPLITS_PATH
from src.datasets.gesture_dataset import GestureDataset


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    torch.manual_seed(worker_seed + worker_id)


def _build_sampler(dataset: GestureDataset, generator: torch.Generator) -> WeightedRandomSampler:
    class_counts = Counter(int(row["label"]) for row in dataset.samples)
    sample_weights = [1.0 / class_counts[int(row["label"])] for row in dataset.samples]
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
        generator=generator,
    )


def build_dataloaders(
    split_csv: Path = SPLITS_PATH,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
) -> dict[str, DataLoader]:
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    datasets = {
        split: GestureDataset(split_csv=split_csv, split=split)
        for split in ("train", "val", "test")
    }

    common_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": _seed_worker,
        "generator": generator,
    }
    if num_workers > 0:
        common_kwargs["persistent_workers"] = True

    return {
        "train": DataLoader(datasets["train"], sampler=_build_sampler(datasets["train"], generator), drop_last=True, **common_kwargs),
        "val": DataLoader(datasets["val"], shuffle=False, **common_kwargs),
        "test": DataLoader(datasets["test"], shuffle=False, **common_kwargs),
    }
