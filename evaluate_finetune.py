# -*- coding: utf-8 -*-
"""对比评估：原始 best.pt vs 微调 best_finetune.pt。

评测集合：
1. 原始验证集 dataset/images/val（200 张，课程数据）@512 / @640
2. 外部验证/测试集 dataset_external（eyadamin / lorinc），整体与分来源 @640

用法：
    python evaluate_finetune.py
    python evaluate_finetune.py --weights models/best_finetune.pt --baseline models/best.pt
输出：
    models/finetune_eval.json     全部指标
    runs/eval_finetune/...        各次 val 输出
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from config import MODEL_PATH, PROJECT_ROOT, YOLO26_REPO

if YOLO26_REPO.exists():
    sys.path.insert(0, str(YOLO26_REPO))

import ultralytics  # noqa: E402
from ultralytics import YOLO  # noqa: E402

ORIG_YAML = PROJECT_ROOT / "dataset" / "cig_butt.yaml"
EXT_DIR = PROJECT_ROOT / "dataset_external"
EXT_YAML = EXT_DIR / "external.yaml"
SUBSET_DIR = PROJECT_ROOT / "outputs" / "_eval_subsets"


def _f(v) -> float:
    try:
        return round(float(v), 6)
    except Exception:
        return 0.0


def _val(model: YOLO, data: Path, split: str, imgsz: int, tag: str) -> dict:
    t = time.time()
    m = model.val(
        data=str(data), split=split, imgsz=imgsz, batch=8, device="0", workers=0,
        project=str(PROJECT_ROOT / "runs" / "eval_finetune"), name=tag, exist_ok=True,
        plots=False, verbose=False, save_json=False,
    )
    b = m.box
    return {
        "precision": _f(b.mp), "recall": _f(b.mr),
        "map50": _f(b.map50), "map75": _f(b.map75), "map50_95": _f(b.map),
        "seconds": round(time.time() - t, 2),
    }


def _subset_yaml(split: str, source_key: str) -> Path | None:
    """按来源生成子集 yaml（通过 txt 图片列表，标签仍按 images->labels 自动映射）。"""
    manifest = EXT_DIR / "manifest.csv"
    if not manifest.exists():
        return None
    rows = list(csv.DictReader(manifest.open(encoding="utf-8-sig")))
    imgs = [str((EXT_DIR / r["image"]).resolve()).replace("\\", "/")
            for r in rows if r["split"] == split and source_key in r["source"]]
    if not imgs:
        return None
    SUBSET_DIR.mkdir(parents=True, exist_ok=True)
    lst = SUBSET_DIR / f"{source_key}_{split}.txt"
    lst.write_text("\n".join(imgs) + "\n", encoding="utf-8")
    yml = SUBSET_DIR / f"{source_key}_{split}.yaml"
    yml.write_text(
        f"path: {EXT_DIR.as_posix()}\ntrain: images/train\nval: {lst.as_posix()}\n"
        "nc: 1\nnames:\n  0: cig_butt\n",
        encoding="utf-8",
    )
    return yml


def _eval_all(model: YOLO, prefix: str) -> dict:
    out: dict = {}
    out["orig_val@512"] = _val(model, ORIG_YAML, "val", 512, f"{prefix}_orig_val_512")
    out["orig_val@640"] = _val(model, ORIG_YAML, "val", 640, f"{prefix}_orig_val_640")
    if EXT_YAML.exists():
        out["ext_val@640"] = _val(model, EXT_YAML, "val", 640, f"{prefix}_ext_val_640")
        out["ext_test@640"] = _val(model, EXT_YAML, "test", 640, f"{prefix}_ext_test_640")
        for split in ("val", "test"):
            for src in ("eyadamin", "lorinc"):
                yml = _subset_yaml(split, src)
                if yml:
                    out[f"{src}_{split}@640"] = _val(model, yml, "val", 640, f"{prefix}_{src}_{split}_640")
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(PROJECT_ROOT / "models" / "best_finetune.pt"))
    parser.add_argument("--baseline", default=str(MODEL_PATH))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "models" / "finetune_eval.json"))
    parser.add_argument("--no-baseline", action="store_true")
    args = parser.parse_args()

    w = Path(args.weights)
    if not w.exists():
        raise FileNotFoundError(f"找不到待评估权重: {w}")
    report: dict = {
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ultralytics": ultralytics.__version__,
        "weights": str(w),
        "models": {},
    }
    print(f"[评估] 微调权重: {w}")
    report["models"]["finetune"] = _eval_all(YOLO(str(w)), "ft")
    b = Path(args.baseline)
    if not args.no_baseline and b.exists() and b.resolve() != w.resolve():
        print(f"[评估] 基线权重: {b}")
        report["models"]["baseline"] = _eval_all(YOLO(str(b)), "base")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    keys = list(report["models"]["finetune"].keys())
    print("\n=== 评估对比 ===")
    print(f"{'集合':<22}{'模型':<10}{'P':>8}{'R':>8}{'mAP50':>8}{'mAP50-95':>10}")
    for k in keys:
        for name in ("baseline", "finetune"):
            if name in report["models"] and k in report["models"][name]:
                m = report["models"][name][k]
                print(f"{k:<22}{name:<10}{m['precision']:>8.4f}{m['recall']:>8.4f}{m['map50']:>8.4f}{m['map50_95']:>10.4f}")
    print(f"\n[输出] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
