import csv
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps
from torch.utils.data import Dataset

from src.config import PROJECT_ROOT, SPLITS_PATH
from src.datasets.transforms import get_split_transform


def _resolve_image_path(path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


class GestureDataset(Dataset):
    def __init__(
        self,
        split_csv: Path = SPLITS_PATH,
        split: str = "train",
        transform: Any | None = None,
        return_path: bool = False,
    ) -> None:
        self.split = split
        self.transform = transform if transform is not None else get_split_transform(split)
        self.return_path = return_path

        with split_csv.open(newline="") as file:
            rows = list(csv.DictReader(file))

        self.samples = [row for row in rows if row["split"] == split]
        if not self.samples:
            raise ValueError(f"No samples found for split '{split}' in {split_csv}")

        self.classes = sorted({row["class_name"] for row in rows})
        self.class_to_idx = {class_name: index for index, class_name in enumerate(self.classes)}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Any, int] | tuple[Any, int, str]:
        row = self.samples[index]
        image_path = _resolve_image_path(row["path"])

        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")

        label = int(row["label"])
        if self.transform is not None:
            image = self.transform(image)

        if self.return_path:
            return image, label, str(image_path)
        return image, label
