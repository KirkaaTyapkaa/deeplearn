"""ЛР4. FP32 проти INT8: експорт, статична квантизація, якість, дослід із потензорними вагами, затримка.

    uv run python main.py --model ../lab3/lab3_model.pt --split ../lab3/split.csv --data /шлях/до/набору

--data вказує на теку з seg_train/ і seg_test/. Перед дослідом пункту 4 діапазони каналів можна
отримати окремо, щоб записати прогноз до запуску:
    uv run python main.py --model ../lab3/lab3_model.pt --split ../lab3/split.csv --ranges-only

Порядок роботи:
[1] контроль поділу й калібрувальної вибірки; зупинка, якщо не збігаються;
[2] експорт lab4_fp32.onnx і перевірка відповідності PyTorch на 1502 зображеннях test;
[3] quant_pre_process і quantize_static -> lab4_int8.onnx (поканальні ваги);
[4] якість FP32 і INT8, парне порівняння;
[5] діапазони каналів, lab4_int8_per_tensor.onnx і його якість;
[6] затримка FP32 і INT8 при B = 1, один потік.
Результати: lab4_results.json і outputs/report.md. Файли .onnx лежать у --work і до репозиторію не додаються.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from convert import channel_ranges, count_nodes, export_fp32, load_lab3_model, pre_process, quantize, ranges_summary
from data import (
    calibration_control,
    calibration_rows,
    load_images,
    load_split,
    part_rows,
    spaced,
    split_control,
)
from measure import (
    environment,
    file_mb,
    latency,
    latency_measured,
    make_session,
    onnx_logits,
    paired,
    quality,
    se_single,
    torch_logits,
)

VARIANTS = {"FP32": "lab4_fp32.onnx", "INT8": "lab4_int8.onnx", "INT8 per-tensor": "lab4_int8_per_tensor.onnx"}


def save_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


# ---------------------------------------------------------------- звіт


def ranges_markdown(summary: dict[str, object]) -> str:
    lines = ["| Згортка | r | log2 r, біта |", "|---|---|---|"]
    lines += [f"| `{row['name']}` | {row['r']:.2f} | {row['log2_r']:.2f} |" for row in summary["top"]]
    lines.append(f"| медіана за {summary['n_conv']} згортками | {summary['median_r']:.2f} | {summary['median_log2_r']:.2f} |")
    return "\n".join(lines)


def quality_markdown(results: dict[str, object]) -> str:
    lines = ["| Варіант | macro-F1 | accuracy | Згода з FP32 | b | c | Δacc ± SE | |b − c| > 2√(b + c) |",
             "|---|---|---|---|---|---|---|---|"]
    for name, q in results["quality"].items():
        p = results["paired"].get(name)
        tail = (f"{p['b']} | {p['c']} | {p['delta_acc']:+.4f} ± {p['se_delta_acc']:.4f} | "
                f"{'так' if p['differs_from_noise'] else 'ні'}") if p else "— | — | — | —"
        lines.append(f"| {name} | {q['macro_f1']:.4f} | {q['accuracy']:.4f} | {q['agreement']:.4f} | {tail} |")
    return "\n".join(lines)


def latency_markdown(results: dict[str, object]) -> str:
    lines = ["| Варіант | Файл, МБ | p50, мс | p95, мс | p50 за раундами, мс |", "|---|---|---|---|---|"]
    for name, t in results["latency"].items():
        rounds = ", ".join(f"{v:.2f}" for v in t["p50_rounds_ms"])
        lines.append(f"| {name} | {results['file_mb'][name]:.2f} | {t['p50_ms']:.2f} | {t['p95_ms']:.2f} | {rounds} |")
    return "\n".join(lines)


def write_report(results: dict[str, object], path: Path) -> None:
    e, x, ratio = results["export"], results["latency_summary"], results["ratios"]
    env = results["environment"]
    text = f"""# ЛР4. Результати (згенеровано main.py)

## Контроль

- train: {results['split']['train']['count']} / {spaced(results['split']['train']['sum'])}; test: {results['split']['test']['count']} / {spaced(results['split']['test']['sum'])}
- калібрування: {results['calibration']['count']} / {spaced(results['calibration']['sum'])}, за класами {results['calibration']['by_class']}

## 1. Експорт

| Величина | Значення |
|---|---|
| max abs різниця логітів | {e['max_abs_diff']:.2e} |
| збіг argmax | {e['argmax_agreement']:.4f} |
| macro-F1 PyTorch | {e['macro_f1_torch']:.4f} |
| macro-F1 ONNX FP32 | {e['macro_f1_onnx']:.4f} |
| вузлів Conv / BatchNormalization | {e['nodes']['Conv']} / {e['nodes']['BatchNormalization']} |
| час експорту, с | {results['times_s']['export']:.2f} |
| час quant_pre_process + quantize_static, с | {results['times_s']['pre_process'] + results['times_s']['quantize']:.2f} |

## 3. Якість

{quality_markdown(results)}

SE частки правильних відповідей однієї моделі FP32: {results['se_single_fp32']:.4f}.

## 4. Діапазони каналів

{ranges_markdown(results['ranges'])}

## 5. Затримка

{latency_markdown(results)}

Прискорення p50: {ratio['speedup_p50']:.2f}; p95: {ratio['speedup_p95']:.2f}; розмір файлу: у {ratio['size']:.2f} раза менший.
Відрізки p50 за раундами не перетинаються: {'так, зміну виміряно' if x['measured'] else 'ні, зміну не виміряно'}.

Середовище: {env['cpu']}; {env['os']}; Python {env['python']}, PyTorch {env['torch']}, ONNX {env['onnx']},
ONNX Runtime {env['onnxruntime']}; потоків {env['threads']}, пакет {env['batch_size']}.
"""
    path.write_text(text, encoding="utf-8", newline="\n")


# ---------------------------------------------------------------- запуск


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="lab3_model.pt")
    parser.add_argument("--split", type=Path, required=True, help="split.csv з ЛР3")
    parser.add_argument("--data", type=Path, help="тека з seg_train/ і seg_test/")
    parser.add_argument("--work", type=Path, default=Path("onnx"), help="тека для файлів .onnx")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--ranges-only", action="store_true", help="лише експорт і діапазони каналів для прогнозу")
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True)
    args.out.mkdir(exist_ok=True)
    paths = {name: args.work / file for name, file in VARIANTS.items()}
    prep = args.work / "lab4_fp32_prep.onnx"

    model, checkpoint = load_lab3_model(args.model)
    img_size = int(checkpoint["img_size"])

    if args.ranges_only:
        export_fp32(model, img_size, paths["FP32"])
        print(ranges_markdown(ranges_summary(channel_ranges(paths["FP32"]))))
        return
    if args.data is None:
        parser.error("потрібен --data")

    print("[1] контроль поділу й калібрувальної вибірки")
    split = load_split(args.split)
    split_check = split_control(split)
    calib_rows = calibration_rows(split)
    calib_check = calibration_control(calib_rows)
    if not (all(c["match"] for c in split_check.values()) and calib_check["match"]):
        raise SystemExit(f"Контроль не збігся: {split_check}, {calib_check}")

    test_rows = part_rows(split, "test")
    test_x, test_y = load_images(args.data, test_rows, "test", img_size)
    calib_x, _ = load_images(args.data, calib_rows, "train", img_size)

    print("[2] експорт і перевірка відповідності")
    times = {"export": export_fp32(model, img_size, paths["FP32"])}
    logits_torch = torch_logits(model, test_x)
    logits = {"FP32": onnx_logits(make_session(paths["FP32"]), test_x)}
    pred_torch, pred_fp32 = logits_torch.argmax(axis=1), logits["FP32"].argmax(axis=1)
    export = {
        "max_abs_diff": float(np.abs(logits["FP32"] - logits_torch).max()),
        "argmax_agreement": float((pred_torch == pred_fp32).mean()),
        "macro_f1_torch": quality(logits_torch, test_y, pred_torch)["macro_f1"],
        "macro_f1_onnx": quality(logits["FP32"], test_y, pred_fp32)["macro_f1"],
        "nodes": count_nodes(paths["FP32"]),
    }

    print("[3] квантизація")
    times["pre_process"] = pre_process(paths["FP32"], prep)
    times["quantize"] = quantize(prep, paths["INT8"], calib_x, per_channel=True)

    print("[4] якість і [5] дослід із потензорними вагами")
    ranges = channel_ranges(paths["FP32"])
    times["quantize_per_tensor"] = quantize(prep, paths["INT8 per-tensor"], calib_x, per_channel=False)
    for name in ("INT8", "INT8 per-tensor"):
        logits[name] = onnx_logits(make_session(paths[name]), test_x)
    quality_table = {name: quality(z, test_y, pred_fp32) for name, z in logits.items()}
    paired_table = {name: paired(z.argmax(axis=1), pred_fp32, test_y) for name, z in logits.items() if name != "FP32"}

    print("[6] затримка")
    sessions = {name: make_session(paths[name]) for name in ("FP32", "INT8")}
    timing = latency(sessions, test_x[:1])
    sizes = {name: file_mb(path) for name, path in paths.items()}

    results = {
        "split": split_check,
        "calibration": calib_check | {"files": calib_rows["file"].tolist()},
        "times_s": times,
        "export": export,
        "quality": quality_table,
        "paired": paired_table,
        "se_single_fp32": se_single(quality_table["FP32"]["accuracy"], len(test_y)),
        "ranges": ranges_summary(ranges),
        "ranges_all": ranges,
        "file_mb": sizes,
        "latency": timing,
        "latency_summary": {"measured": latency_measured(timing["FP32"], timing["INT8"])},
        "ratios": {
            "size": sizes["FP32"] / sizes["INT8"],
            "speedup_p50": timing["FP32"]["p50_ms"] / timing["INT8"]["p50_ms"],
            "speedup_p95": timing["FP32"]["p95_ms"] / timing["INT8"]["p95_ms"],
        },
        "environment": environment(),
    }
    save_json(Path("lab4_results.json"), results)
    write_report(results, args.out / "report.md")
    print((args.out / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
