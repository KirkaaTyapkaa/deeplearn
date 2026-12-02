"""ЛР4, пункт 6. Арифметична інтенсивність шарів моделі для пояснення прискорення моделлю даху.

    uv run python roofline.py --model ../lab3/lab3_model.pt

Для кожної згортки й повнозв'язного шару на вході 1 × 3 × H × W (H, W з img_size, B = 1):
C = 2 · MACs операцій, Q = b · (ваги + вхід + вихід) байтів, I = C / Q, як у лекції 9;
b = 4 для FP32 і b = 1 для INT8. Результат - outputs/roofline.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from convert import load_lab3_model

BYTES = {"FP32": 4, "INT8": 1}


def layer_costs(model: torch.nn.Module, img_size: int) -> list[dict[str, object]]:
    """MACs і кількість елементів ваг, входу й виходу кожного Conv2d і Linear за один прохід."""
    rows: list[dict[str, object]] = []

    def hook(module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        weight = module.weight
        per_output = weight[0].numel() if isinstance(module, torch.nn.Conv2d) else weight.shape[1]
        rows.append({
            "name": names[module],
            "macs": output.numel() * per_output,
            "weights": weight.numel(),
            "input": inputs[0].numel(),
            "output": output.numel(),
        })

    names = {m: n for n, m in model.named_modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))}
    handles = [m.register_forward_hook(hook) for m in names]
    with torch.no_grad():
        model(torch.zeros(1, 3, img_size, img_size))
    for handle in handles:
        handle.remove()

    for row in rows:
        elements = row["weights"] + row["input"] + row["output"]
        for dtype, b in BYTES.items():
            row[f"intensity_{dtype}"] = 2 * row["macs"] / (b * elements)
    return rows


def summary(rows: list[dict[str, object]]) -> dict[str, object]:
    convs = [row for row in rows if row["name"] != "fc"]
    macs = sum(row["macs"] for row in rows)
    elements = sum(row["weights"] + row["input"] + row["output"] for row in rows)
    result: dict[str, object] = {"layers": len(rows), "macs": macs, "ops": 2 * macs}
    for dtype, b in BYTES.items():
        values = [row[f"intensity_{dtype}"] for row in convs]
        result[dtype] = {
            "bytes": b * elements,
            "intensity_total": 2 * macs / (b * elements),
            "conv_intensity_min": min(values),
            "conv_intensity_max": max(values),
        }
    return result


def markdown(rows: list[dict[str, object]]) -> str:
    lines = ["| Шар | MACs, млн | I FP32, оп/байт | I INT8, оп/байт |", "|---|---|---|---|"]
    for row in rows:
        lines.append(f"| {row['name']} | {row['macs'] / 1e6:.1f} | {row['intensity_FP32']:.1f} | {row['intensity_INT8']:.1f} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="lab3_model.pt")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)

    model, checkpoint = load_lab3_model(args.model)
    rows = layer_costs(model, int(checkpoint["img_size"]))
    total = summary(rows)
    payload = {"summary": total, "layers": rows}
    (args.out / "roofline.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8", newline="\n")
    print(markdown(rows))
    print(f"\nУсього: {total['macs'] / 1e6:.0f} млн MACs, {total['ops'] / 1e9:.2f} млрд операцій.")
    for dtype in BYTES:
        t = total[dtype]
        print(f"{dtype}: {t['bytes'] / 1e6:.1f} МБ, I мережі {t['intensity_total']:.1f} оп/байт, "
              f"I згорток від {t['conv_intensity_min']:.1f} до {t['conv_intensity_max']:.1f} оп/байт")


if __name__ == "__main__":
    main()
