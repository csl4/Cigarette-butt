# -*- coding: utf-8 -*-
"""从逐轮保存的微调权重（epoch0.pt, epoch1.pt, ...）中联合挑选最佳权重。

背景：微调训练默认只按原始 val（200 张课程数据）挑 best.pt，而原始 val 早已接近饱和
（mAP50≈1.0），无法反映模型在外部真实场景上的好坏。本脚本对每一轮的 epochN.pt：
  1) 在外部验证集 dataset_external（val 460 张）上评估 @640
  2) 在原始验证集 dataset/images/val（200 张）上评估 @640
联合分数 = 0.5 * 外部 val mAP@0.5:0.95 + 0.5 * 原始 val mAP@0.5:0.95
选联合分数最高的一轮作为最终微调权重（外部 test 194 张不参与挑选，只用于最后汇报）。

用法：
    python select_finetune_weight.py
    python select_finetune_weight.py --run-dir runs/finetune/cig_butt_yolo26n_ft_v2/weights \
        --export models/best_finetune_v2.pt
输出：
    models/finetune_v2_epoch_scores.csv / .json   每一轮的完整指标
    models/best_finetune_v2.pt                    联合最优权重
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from config import PROJECT_ROOT, YOLO26_REPO

if YOLO26_REPO.exists():
    sys.path.insert(0, str(YOLO26_REPO))

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.utils.torch_utils import strip_optimizer  # noqa: E402

ORIG_YAML = PROJECT_ROOT / "dataset" / "cig_butt.yaml"
EXT_YAML = PROJECT_ROOT / "dataset_external" / "external.yaml"


def _f(v) -> float:
    try:
        return round(float(v), 6)
    except Exception:
        return 0.0


def _quick_val(weight: Path, data: Path, split: str, tag: str, imgsz: int) -> dict:
    model = YOLO(str(weight))
    m = model.val(
        data=str(data), split=split, imgsz=imgsz, batch=8, device="0", workers=0,
        project=str(PROJECT_ROOT / "runs" / "select_weight"), name=tag, exist_ok=True,
        plots=False, verbose=False, save_json=False,
    )
    b = m.box
    return {
        "precision": _f(b.mp), "recall": _f(b.mr),
        "map50": _f(b.map50), "map75": _f(b.map75), "map50_95": _f(b.map),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="联合挑选微调权重（外部 val + 原始 val）")
    parser.add_argument("--run-dir", default=str(PROJECT_ROOT / "runs" / "finetune" / "cig_butt_yolo26n_ft_v2" / "weights"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--ext-weight", type=float, default=0.5, help="联合分数中外部 val 的权重")
    parser.add_argument("--export", default=str(PROJECT_ROOT / "models" / "best_finetune_v2.pt"))
    parser.add_argument("--out-json", default=str(PROJECT_ROOT / "models" / "finetune_v2_epoch_scores.json"))
    parser.add_argument("--epochs", type=str, default="", help="只评估指定轮次，如 20,25,30（默认全部 epoch*.pt）")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(f"找不到权重目录: {run_dir}")
    ckpts = sorted(
        run_dir.glob("epoch*.pt"),
        key=lambda p: int("".join(ch for ch in p.stem if ch.isdigit()) or -1),
    )
    if args.epochs:
        keep = {int(x) for x in args.epochs.split(",") if x.strip().isdigit()}
        ckpts = [p for p in ckpts if int("".join(ch for ch in p.stem if ch.isdigit())) in keep]
    if not ckpts:
        raise FileNotFoundError(f"{run_dir} 下没有 epoch*.pt，请确认训练时传了 --save-period 1")
    print(f"[挑选] 权重目录: {run_dir}")
    print(f"[挑选] 待评估 {len(ckpts)} 个轮次权重，指标均为 @{args.imgsz}")

    rows: list[dict] = []
    for i, ckpt in enumerate(ckpts, 1):
        epoch = int("".join(ch for ch in ckpt.stem if ch.isdigit()))
        t = time.time()
        ext = _quick_val(ckpt, EXT_YAML, "val", f"ext_epoch{epoch}", args.imgsz)
        torch.cuda.empty_cache()
        orig = _quick_val(ckpt, ORIG_YAML, "val", f"orig_epoch{epoch}", args.imgsz)
        torch.cuda.empty_cache()
        joint = round(args.ext_weight * ext["map50_95"] + (1 - args.ext_weight) * orig["map50_95"], 6)
        row = {
            "epoch_file": ckpt.name,
            "epoch": epoch + 1,  # 文件名 epochN.pt 的 N 从 0 开始，展示用 1 起始轮次
            "ext_map50": ext["map50"],
            "ext_map75": ext["map75"],
            "ext_map50_95": ext["map50_95"],
            "ext_precision": ext["precision"],
            "ext_recall": ext["recall"],
            "orig_map50": orig["map50"],
            "orig_map50_95": orig["map50_95"],
            "orig_precision": orig["precision"],
            "orig_recall": orig["recall"],
            "joint_score": joint,
        }
        rows.append(row)
        print(
            f"  [{i:>2}/{len(ckpts)}] {ckpt.name:<12} 轮次{row['epoch']:>3} | "
            f"ext mAP50={ext['map50']:.4f} mAP50-95={ext['map50_95']:.4f} | "
            f"orig mAP50-95={orig['map50_95']:.4f} | joint={joint:.4f} ({time.time() - t:.1f}s)",
            flush=True,
        )

    best = max(rows, key=lambda r: (r["joint_score"], r["epoch"]))
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "selected_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_dir": str(run_dir),
        "imgsz": args.imgsz,
        "formula": f"joint = {args.ext_weight} * ext_val_mAP50_95 + {1 - args.ext_weight:.2f} * orig_val_mAP50_95",
        "best": best,
        "epochs": rows,
    }
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    out_csv = out_json.with_suffix(".csv")
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    export = Path(args.export)
    src = run_dir / best["epoch_file"]
    if export.resolve() != src.resolve():
        # epochN.pt 是训练中 checkpoint（含优化器状态，约 26MB），导出时剥离为部署用的 FP16 权重
        strip_optimizer(str(src), str(export))
    print(f"\n[最优] 轮次 {best['epoch']} ({best['epoch_file']}) joint={best['joint_score']:.4f} "
          f"| ext mAP50-95={best['ext_map50_95']:.4f} (mAP50={best['ext_map50']:.4f}) "
          f"| orig mAP50-95={best['orig_map50_95']:.4f}")
    print(f"[导出] {export} ({export.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"[明细] {out_json} / {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
