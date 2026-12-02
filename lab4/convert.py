"""ЛР4. Модель: завантаження з ЛР3, експорт в ONNX, статична квантизація, діапазони каналів.

Налаштування експорту й квантизації зафіксовано умовою; решта аргументів за замовчуванням.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)
from torchvision.models import resnet18

from data import CLASSES

OPSET = 17


# ---------------------------------------------------------------- модель ЛР3


def load_lab3_model(path: Path) -> tuple[torch.nn.Module, dict[str, object]]:
    """resnet18(weights=None), fc = Linear(512, 6), state_dict з lab3_model.pt, eval()."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(checkpoint["classes"]) != CLASSES:
        raise SystemExit(f"Порядок класів у {path} {checkpoint['classes']} не збігається з {CLASSES}.")
    model = resnet18(weights=None)
    model.fc = torch.nn.Linear(512, len(CLASSES))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


# ---------------------------------------------------------------- експорт


def export_fp32(model: torch.nn.Module, img_size: int, path: Path) -> float:
    """Експорт TorchScript-шляхом (dynamo=False), opset 17, змінний розмір пакета. Повертає час, с."""
    dummy = torch.zeros(1, 3, img_size, img_size)
    start = time.perf_counter()
    torch.onnx.export(
        model,
        (dummy,),
        str(path),
        dynamo=False,
        opset_version=OPSET,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    return time.perf_counter() - start


def count_nodes(path: Path, op_types: tuple[str, ...] = ("Conv", "BatchNormalization")) -> dict[str, int]:
    graph = onnx.load(str(path)).graph
    return {op: sum(node.op_type == op for node in graph.node) for op in op_types}


# ---------------------------------------------------------------- квантизація


class ImageReader(CalibrationDataReader):
    """Калібрувальні зображення по одному, форма (1, 3, H, W)."""

    def __init__(self, images: np.ndarray, input_name: str = "input"):
        self.images = images
        self.input_name = input_name
        self.position = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self.position == len(self.images):
            return None
        batch = self.images[self.position : self.position + 1]
        self.position += 1
        return {self.input_name: batch}

    def rewind(self) -> None:
        self.position = 0


def pre_process(fp32: Path, prep: Path) -> float:
    start = time.perf_counter()
    quant_pre_process(str(fp32), str(prep), skip_symbolic_shape=True)
    return time.perf_counter() - start


def quantize(prep: Path, out: Path, calibration: np.ndarray, per_channel: bool) -> float:
    """quantize_static: QDQ, активації QUInt8, ваги QInt8, MinMax. Повертає час, с."""
    start = time.perf_counter()
    quantize_static(
        str(prep),
        str(out),
        ImageReader(calibration),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        calibrate_method=CalibrationMethod.MinMax,
    )
    return time.perf_counter() - start


# ---------------------------------------------------------------- діапазони каналів


def channel_ranges(path: Path) -> list[dict[str, object]]:
    """Для кожного Conv: α_c = max|w| вихідного каналу, r = max α_c / median α_c і log2 r."""
    graph = onnx.load(str(path)).graph
    weights = {init.name: init for init in graph.initializer}
    rows = []
    for node in graph.node:
        if node.op_type != "Conv":
            continue
        w = numpy_helper.to_array(weights[node.input[1]])
        alpha = np.abs(w).reshape(w.shape[0], -1).max(axis=1)
        r = float(alpha.max() / np.median(alpha))
        rows.append({"name": node.name, "shape": list(w.shape), "alpha_max": float(alpha.max()),
                     "alpha_median": float(np.median(alpha)), "r": r, "log2_r": float(np.log2(r))})
    return rows


def ranges_summary(rows: list[dict[str, object]], top: int = 3) -> dict[str, object]:
    """Три згортки з найбільшим r і медіана r за всіма згортками."""
    ordered = sorted(rows, key=lambda row: row["r"], reverse=True)
    median_r = float(np.median([row["r"] for row in rows]))
    return {
        "top": [{"name": row["name"], "r": row["r"], "log2_r": row["log2_r"]} for row in ordered[:top]],
        "median_r": median_r,
        "median_log2_r": float(np.log2(median_r)),
        "n_conv": len(rows),
    }
