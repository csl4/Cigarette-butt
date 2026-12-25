# -*- coding: utf-8 -*-
"""温和增强微调：逐轮权重联合挑选（外部真实 val + 原始 val + 温和异色 val）。

联合分数 = 0.5 * 外部真实 val mAP50-95 (640)
         + 0.25 * 原始 val mAP50-95 (640)
         + 0.25 * 温和异色 val mAP50-95 (640)
同时计算当前部署权重 models/best.pt 的联合分数作为参照，只有在「外部真实 val 不退化、
联合分数更高」时才建议替换部署权重。

用法：
    python select_aug_weight.py \
        --run-dir runs/finetune/cig_butt_yolo26n_ft_aug_mild/weights \
        --export models/best_finetune_aug_mild.pt
输出：
    models/aug_mild_epoch_scores.json / .csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from config import MODEL_PATH, PROJECT_ROOT, YOLO26_REPO

if YOLO26_REPO.exists():
    sys.path.insert(0, str(YOLO26_REPO))

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.utils.torch_utils import strip_optimizer  # noqa: E402

ORIG_YAML = PROJECT_ROOT / "dataset" / "cig_butt.yaml"
EXT_YAML = PROJECT_ROOT / "dataset_external" / "external.yaml"
DEFAULT_COLOR_YAML = PROJECT_ROOT / "dataset_aug_mild" / "val_color_mild.yaml"


def _f(v) -> float:
    try:
        return round(float(v), 6)
    except Exception:
        return 0.0


def _quick_val(weight: Path, data: Path, split: str, tag: str, imgsz: int) -> dict:
    model = YOLO(str(weight))
    m = model.val(
        data=str(data), split=split, imgsz=imgsz, batch=8, device="0", workers=0,
        project=str(PROJECT_ROOT / "runs" / "select_aug_weight"), name=tag, exist_ok=True,
        plots=False, verbose=False, save_json=False,
    )
    b = m.box
    del model
    torch.cuda.empty_cache()
    return {
        "precision": _f(b.mp), "recall": _f(b.mr),
        "map50": _f(b.map50), "map75": _f(b.map75), "map50_95": _f(b.map),
    }


def _joint(ext: dict, orig: dict, color: dict) -> float:
    return round(0.5 * ext["map50_95"] + 0.25 * orig["map50_95"] + 0.25 * color["map50_95"], 6)


def main() -> int:
    ap = argparse.ArgumentParser(description="温和增强微调逐轮联合挑选")
    ap.add_argument("--run-dir", default=str(PROJECT_ROOT / "runs" / "finetune" / "cig_butt_yolo26n_ft_aug_mild" / "weights"))
    ap.add_argument("--color-yaml", default=str(DEFAULT_COLOR_YAML))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=str, default="", help="只评估指定轮次文件（如 4,9,14），默认全部 epoch*.pt")
    ap.add_argument("--extra", nargs="*", default=[], help="额外待评估权重（如训练导出的 best_raw.pt）")
    ap.add_argument("--baseline", default=str(MODEL_PATH))
    ap.add_argument("--export", default=str(PROJECT_ROOT / "models" / "best_finetune_aug_mild.pt"))
    ap.add_argument("--out-json", default=str(PROJECT_ROOT / "models" / "aug_mild_epoch_scores.json"))
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    color_yaml = Path(args.color_yaml)
    ckpts = sorted(run_dir.glob("epoch*.pt"),
                   key=lambda p: int("".join(ch for ch in p.stem if ch.isdigit()) or -1))
    if args.epochs:
        keep = {int(x) for x in args.epochs.split(",") if x.strip().isdigit()}
        ckpts = [p for p in ckpts if int("".join(ch for ch in p.stem if ch.isdigit())) in keep]
    if not ckpts:
        raise FileNotFoundError(f"{run_dir} 下没有 epoch*.pt，请确认训练传了 --save-period")
    if args.extra:
        for extra in args.extra:
            p = Path(extra)
            if p.exists() and p not in ckpts:
                ckpts.append(p)
    print(f"[挑选] 权重目录: {run_dir}（{len(ckpts)} 个权重）", flush=True)
    print(f"[挑选] 异色验证集: {color_yaml} @{args.imgsz}", flush=True)

    base = Path(args.baseline)
    baseline_row = None
    if base.exists():
        t = time.time()
        ext = _quick_val(base, EXT_YAML, "val", "base_ext", args.imgsz)
        orig = _quick_val(base, ORIG_YAML, "val", "base_orig", args.imgsz)
        color = _quick_val(base, color_yaml, "val", "base_color", args.imgsz)
        baseline_row = {
            "epoch_file": base.name, "weight_path": str(base), "epoch": 0,
            "ext_map50": ext["map50"], "ext_map50_95": ext["map50_95"],
            "orig_map50": orig["map50"], "orig_map50_95": orig["map50_95"],
            "color_map50": color["map50"], "color_map50_95": color["map50_95"],
            "joint_score": _joint(ext, orig, color),
        }
        print(f"  [基线] {base.name} | ext={ext['map50_95']:.4f} orig={orig['map50_95']:.4f} "
              f"color={color['map50_95']:.4f} joint={baseline_row['joint_score']:.4f} ({time.time()-t:.1f}s)",
              flush=True)

    rows = []
    for i, ckpt in enumerate(ckpts, 1):
        digits = "".join(ch for ch in ckpt.stem if ch.isdigit())
        epoch = int(digits) + 1 if digits else 0
        t = time.time()
        ext = _quick_val(ckpt, EXT_YAML, "val", f"ext_{ckpt.stem}", args.imgsz)
        orig = _quick_val(ckpt, ORIG_YAML, "val", f"orig_{ckpt.stem}", args.imgsz)
        color = _quick_val(ckpt, color_yaml, "val", f"color_{ckpt.stem}", args.imgsz)
        row = {
            "epoch_file": ckpt.name, "weight_path": str(ckpt), "epoch": epoch,
            "ext_map50": ext["map50"], "ext_map50_95": ext["map50_95"],
            "orig_map50": orig["map50"], "orig_map50_95": orig["map50_95"],
            "color_map50": color["map50"], "color_map50_95": color["map50_95"],
            "joint_score": _joint(ext, orig, color),
        }
        rows.append(row)
        print(f"  [{i:>2}/{len(ckpts)}] {ckpt.name:<12} 轮次{epoch:>3} | "
              f"ext={ext['map50_95']:.4f} orig={orig['map50_95']:.4f} "
              f"color={color['map50_95']:.4f} joint={row['joint_score']:.4f} ({time.time()-t:.1f}s)",
              flush=True)

    best = max(rows, key=lambda r: (r["joint_score"], r["epoch"]))
    report = {
        "selected_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_dir": str(run_dir), "imgsz": args.imgsz,
        "formula": "joint = 0.5*ext_val_mAP50_95 + 0.25*orig_val_mAP50_95 + 0.25*color_mild_mAP50_95",
        "baseline": baseline_row, "best": best, "epochs": rows,
        "recommend_replace": bool(
            baseline_row
            and best["ext_map50_95"] >= baseline_row["ext_map50_95"] - 0.01
            and best["joint_score"] > baseline_row["joint_score"]
            and best["color_map50_95"] > baseline_row["color_map50_95"] + 0.02
        ),
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    all_rows = ([baseline_row] if baseline_row else []) + rows
    with out_json.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    export = Path(args.export)
    strip_optimizer(best["weight_path"], str(export))
    print(f"\n[最优] 轮次 {best['epoch']} ({best['epoch_file']}) joint={best['joint_score']:.4f} "
          f"| ext={best['ext_map50_95']:.4f} orig={best['orig_map50_95']:.4f} color={best['color_map50_95']:.4f}")
    print(f"[建议] 替换 models/best.pt: {report['recommend_replace']}")
    print(f"[导出] {export} ({export.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"[明细] {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
