"""ЛР4. Вимірювання: сесії ONNX Runtime, якість із парним порівнянням, затримка, середовище."""

from __future__ import annotations

import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import sklearn
import torch
import torchvision
from sklearn.metrics import accuracy_score, f1_score

BATCH_EVAL = 64
THREADS = 1
ROUNDS = 3
WARMUP = 20
REPEATS = 100


# ---------------------------------------------------------------- логіти


def make_session(path: Path) -> ort.InferenceSession:
    """CPUExecutionProvider, 1 потік всередині й між операторами, оптимізація графа за замовчуванням."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.inter_op_num_threads = THREADS
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def onnx_logits(session: ort.InferenceSession, images: np.ndarray) -> np.ndarray:
    return np.concatenate([
        session.run(["logits"], {"input": images[i : i + BATCH_EVAL]})[0] for i in range(0, len(images), BATCH_EVAL)
    ])


def torch_logits(model: torch.nn.Module, images: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return np.concatenate([
            model(torch.from_numpy(images[i : i + BATCH_EVAL])).numpy() for i in range(0, len(images), BATCH_EVAL)
        ])


# ---------------------------------------------------------------- якість


def quality(logits: np.ndarray, labels: np.ndarray, reference_pred: np.ndarray) -> dict[str, float]:
    """macro-F1, accuracy і згода передбачень з FP32."""
    pred = logits.argmax(axis=1)
    return {
        "macro_f1": float(f1_score(labels, pred, average="macro")),
        "accuracy": float(accuracy_score(labels, pred)),
        "agreement": float((pred == reference_pred).mean()),
    }


def paired(pred: np.ndarray, reference_pred: np.ndarray, labels: np.ndarray) -> dict[str, object]:
    """b: варіант правий, FP32 ні; c: навпаки. Δacc = (b − c)/n, SE = √(b + c)/n, правило |b − c| ≤ 2√(b + c)."""
    right, right_ref = pred == labels, reference_pred == labels
    b, c, n = int((right & ~right_ref).sum()), int((~right & right_ref).sum()), len(labels)
    threshold = 2 * np.sqrt(b + c)
    return {
        "b": b,
        "c": c,
        "n": n,
        "delta_acc": (b - c) / n,
        "se_delta_acc": float(np.sqrt(b + c) / n),
        "threshold": float(threshold),
        "differs_from_noise": bool(abs(b - c) > threshold),
    }


def se_single(accuracy: float, n: int) -> float:
    """Стандартна похибка частки правильних відповідей однієї моделі, √(p(1 − p)/n)."""
    return float(np.sqrt(accuracy * (1 - accuracy) / n))


# ---------------------------------------------------------------- затримка


def time_calls(session: ort.InferenceSession, x: np.ndarray) -> list[float]:
    """20 прогрівальних викликів без запису, потім 100 вимірів; у вимірі лише sess.run, мс."""
    feed = {"input": x}
    for _ in range(WARMUP):
        session.run(["logits"], feed)
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        session.run(["logits"], feed)
        times.append((time.perf_counter() - start) * 1000)
    return times


def latency(sessions: dict[str, ort.InferenceSession], x: np.ndarray) -> dict[str, dict[str, object]]:
    """Три раунди; у кожному варіанти по черзі (FP32, потім INT8). p50 і p95 за 300 вимірами, p50 кожного раунду."""
    samples: dict[str, list[list[float]]] = {name: [] for name in sessions}
    for _ in range(ROUNDS):
        for name, session in sessions.items():
            samples[name].append(time_calls(session, x))
    result = {}
    for name, rounds in samples.items():
        flat = np.concatenate(rounds)
        result[name] = {
            "p50_ms": float(np.percentile(flat, 50)),
            "p95_ms": float(np.percentile(flat, 95)),
            "p50_rounds_ms": [float(np.percentile(r, 50)) for r in rounds],
            "samples_ms": rounds,
        }
    return result


def latency_measured(a: dict[str, object], b: dict[str, object]) -> bool:
    """Зміна виміряна, якщо відрізки [min, max] p50 за раундами не перетинаються."""
    lo_a, hi_a = min(a["p50_rounds_ms"]), max(a["p50_rounds_ms"])
    lo_b, hi_b = min(b["p50_rounds_ms"]), max(b["p50_rounds_ms"])
    return hi_a < lo_b or hi_b < lo_a


def file_mb(path: Path) -> float:
    return path.stat().st_size / 1e6


# ---------------------------------------------------------------- середовище


def cpu_name() -> str:
    """Назва процесора: на Windows через CIM, на macOS через sysctl, на Linux з /proc/cpuinfo."""
    system = platform.system()
    try:
        if system == "Windows":
            command = ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"]
            return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
        if system == "Darwin":
            command = ["sysctl", "-n", "machdep.cpu.brand_string"]
            return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return platform.processor()


def environment() -> dict[str, object]:
    return {
        "cpu": cpu_name(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "threads": THREADS,
        "batch_size": 1,
    }
