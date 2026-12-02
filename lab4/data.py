"""ЛР4. Дані: поділ із ЛР3, контроль поділу, калібрувальна вибірка і перетворення.

Окремий запуск перевіряє поділ і калібрувальну вибірку за контрольними числами умови:
    uv run python data.py --split ../lab3/split.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torchvision import transforms

CLASSES = ("buildings", "forest", "glacier", "mountain", "sea", "street")
PART_DIR = {"train": Path("seg_train", "seg_train"), "test": Path("seg_test", "seg_test")}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

CALIBRATION_SIZE = 200
CALIBRATION_SEED = 0

# Контрольні числа умови: (кількість, сума числових імен файлів).
CONTROL_SPLIT = {"train": (1200, 11_993_084), "test": (1502, 33_351_444)}
CONTROL_CALIBRATION = (200, 1_921_470)
CONTROL_CALIBRATION_CLASSES = {"buildings": 40, "forest": 35, "glacier": 36, "mountain": 33, "sea": 29, "street": 27}


def eval_transform(img_size: int) -> transforms.Compose:
    """Те саме перетворення, що для test у ЛР3; застосовується і до калібрувальних зображень."""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def spaced(n: int) -> str:
    """33351444 -> 33 351 444."""
    return f"{n:,}".replace(",", " ")


def file_numbers(rows: pd.DataFrame) -> pd.Series:
    """20057.jpg -> 20057."""
    return rows["file"].str.removesuffix(".jpg").astype(int)


# ---------------------------------------------------------------- поділ


def load_split(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def part_rows(split: pd.DataFrame, part: str) -> pd.DataFrame:
    """Рядки однієї частини в порядку split.csv."""
    return split[split["part"] == part].reset_index(drop=True)


def split_control(split: pd.DataFrame) -> dict[str, dict[str, object]]:
    """Кількість і сума імен для train і test проти рядка «Разом» контрольної таблиці ЛР3."""
    result = {}
    for part, expected in CONTROL_SPLIT.items():
        rows = part_rows(split, part)
        got = (len(rows), int(file_numbers(rows).sum()))
        result[part] = {"count": got[0], "sum": got[1], "match": got == expected}
    return result


# ---------------------------------------------------------------- калібрування


def calibration_rows(split: pd.DataFrame) -> pd.DataFrame:
    """Рядки train, відсортовані за іменем файлу як рядки; беруться номери permutation(1200)[:200]."""
    train = part_rows(split, "train").sort_values("file", key=lambda s: s.astype(str)).reset_index(drop=True)
    idx = np.random.default_rng(CALIBRATION_SEED).permutation(len(train))[:CALIBRATION_SIZE]
    return train.iloc[idx].reset_index(drop=True)


def calibration_control(rows: pd.DataFrame) -> dict[str, object]:
    by_class = {label: int((rows["label"] == label).sum()) for label in CLASSES}
    count, total = len(rows), int(file_numbers(rows).sum())
    return {
        "count": count,
        "sum": total,
        "by_class": by_class,
        "match": (count, total) == CONTROL_CALIBRATION and by_class == CONTROL_CALIBRATION_CLASSES,
    }


# ---------------------------------------------------------------- зображення


def load_images(root: Path, rows: pd.DataFrame, part: str, img_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Масив float32 (N, 3, H, W) після перетворення і мітки, у порядку рядків."""
    transform = eval_transform(img_size)
    images = [
        transform(Image.open(root / PART_DIR[part] / label / file).convert("RGB")).numpy()
        for file, label in zip(rows["file"], rows["label"], strict=True)
    ]
    labels = np.array([CLASSES.index(label) for label in rows["label"]], dtype=np.int64)
    return np.stack(images).astype(np.float32), labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", type=Path, required=True, help="split.csv з ЛР3")
    args = parser.parse_args()

    split = load_split(args.split)
    for part, c in split_control(split).items():
        print(f"{part}: {c['count']} зображень, сума імен {spaced(c['sum'])}, збіг: {'так' if c['match'] else 'НІ'}")
    c = calibration_control(calibration_rows(split))
    print(f"калібрування: {c['count']} зображень, сума імен {spaced(c['sum'])}")
    print(f"за класами: {c['by_class']}")
    print(f"збіг із контролем: {'так' if c['match'] else 'НІ'}")


if __name__ == "__main__":
    main()
