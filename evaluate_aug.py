# -*- coding: utf-8 -*-
"""增强微调权重 vs 当前部署权重（v1）并排评估。

评测集合（全部与训练数据无关）：
1. 原始验证集 dataset/images/val（200 张）@512 / @640
2. 异色验证集 dataset_aug/val_color（200 张，固定色相偏移 + 标注框内改色）@512 / @640
3. 外部真实数据 dataset_external val(460) / test(194) @640
4. dataset/images/test（10 张无标注真实图）检出数（conf=0.25）@512 / @640

用法：
    python evaluate_aug.py --weights models/best_finetune_aug_raw.pt --baseline models/best.pt
输出：
    models/aug_eval.json
    runs/eval_aug/...
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from config import MODEL_PATH, PROJECT_ROOT, YOLO26_REPO

if YOLO26_REPO.exists():
    sys.path.insert(0, str(YOLO26_REPO))

import ultralytics  # noqa: E402
from ultralytics import YOLO  # noqa: E402

ORIG_YAML = PROJECT_ROOT / "dataset" / "cig_butt.yaml"
COLOR_YAML = PROJECT_ROOT / "dataset_aug" / "val_color.yaml"
EXT_YAML = PROJECT_ROOT / "dataset_external" / "external.yaml"
REAL_TEST_DIR = PROJECT_ROOT / "dataset" / "images" / "test"
OUT_ROOT = PROJECT_ROOT / "runs" / "eval_aug"


def _f(v) -> float:
    try:
        return round(float(v), 6)
    except Exception:
        return 0.0


def _val(model: YOLO, data: Path, split: str, imgsz: int, tag: str) -> dict:
    t = time.time()
    m = model.val(
        data=str(data), split=split, imgsz=imgsz, batch=8, device="0", workers=0,
        project=str(OUT_ROOT), name=tag, exist_ok=True,
        plots=False, verbose=False, save_json=False,
    )
    b = m.box
    return {
        "precision": _f(b.mp), "recall": _f(b.mr),
        "map50": _f(b.map50), "map75": _f(b.map75), "map50_95": _f(b.map),
        "seconds": round(time.time() - t, 2),
    }


def _real_test(model: YOLO, imgsz: int, conf: float, tag: str) -> dict:
    """无标注真实图：统计检出框数、有检出图片数、最高置信度。"""
    src = sorted(
        p for p in REAL_TEST_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    ) if REAL_TEST_DIR.exists() else []
    if not src:
        return {"images": 0, "det_total": 0, "images_with_det": 0, "mean_max_conf": 0.0, "per_image": []}
    t = time.time()
    per_image = []
    det_total = 0
    with_det = 0
    max_confs = []
    for r in model.predict(
        source=[str(p) for p in src], conf=conf, imgsz=imgsz, device="0",
        batch=4, save=False, verbose=False, stream=True,
    ):
        n = len(r.boxes)
        mc = float(r.boxes.conf.max()) if n else 0.0
        det_total += n
        with_det += 1 if n else 0
        if n:
            max_confs.append(mc)
        per_image.append({"image": Path(r.path).name, "boxes": n, "max_conf": round(mc, 4)})
    return {
        "images": len(src), "conf": conf, "imgsz": imgsz,
        "det_total": det_total, "images_with_det": with_det,
        "mean_max_conf": round(sum(max_confs) / len(max_confs), 4) if max_confs else 0.0,
        "seconds": round(time.time() - t, 2),
        "per_image": per_image,
    }


def _eval_model(weights: Path, tag: str, color_yaml: Path | None = None,
                color_name: str = "color_val") -> dict:
    color_yaml = color_yaml or COLOR_YAML
    model = YOLO(str(weights))
    out: dict = {}
    out["orig_val@512"] = _val(model, ORIG_YAML, "val", 512, f"{tag}_orig_512")
    out["orig_val@640"] = _val(model, ORIG_YAML, "val", 640, f"{tag}_orig_640")
    if color_yaml.exists():
        out[f"{color_name}@512"] = _val(model, color_yaml, "val", 512, f"{tag}_color_512")
        out[f"{color_name}@640"] = _val(model, color_yaml, "val", 640, f"{tag}_color_640")
    if EXT_YAML.exists():
        out["ext_val@640"] = _val(model, EXT_YAML, "val", 640, f"{tag}_ext_val_640")
        out["ext_test@640"] = _val(model, EXT_YAML, "test", 640, f"{tag}_ext_test_640")
        out["ext_val@512"] = _val(model, EXT_YAML, "val", 512, f"{tag}_ext_val_512")
    out["real_test@512"] = _real_test(model, 512, 0.25, f"{tag}_rt_512")
    out["real_test@640"] = _real_test(model, 640, 0.25, f"{tag}_rt_640")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="增强微调权重并排评估")
    parser.add_argument("--weights", default=str(PROJECT_ROOT / "models" / "best_finetune_aug_raw.pt"))
    parser.add_argument("--baseline", default=str(MODEL_PATH))
    parser.add_argument("--color-yaml", default=str(COLOR_YAML), help="异色验证集 yaml")
    parser.add_argument("--color-name", default="color_val", help="报告中异色集合的键名前缀")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "models" / "aug_eval.json"))
    parser.add_argument("--skip-baseline", action="store_true")
    args = parser.parse_args()

    color_yaml = Path(args.color_yaml)
    w = Path(args.weights)
    b = Path(args.baseline)
    if not w.exists():
        raise FileNotFoundError(f"找不到候选权重: {w}")
    report: dict = {
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ultralytics": ultralytics.__version__,
        "candidate": str(w),
        "baseline": str(b),
        "color_yaml": str(color_yaml),
        "models": {},
    }
    print(f"[评估] 候选权重: {w}", flush=True)
    report["models"]["candidate"] = _eval_model(w, "cand", color_yaml, args.color_name)
    if not args.skip_baseline and b.exists() and b.resolve() != w.resolve():
        print(f"[评估] 基线权重: {b}", flush=True)
        report["models"]["baseline"] = _eval_model(b, "base", color_yaml, args.color_name)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    names = list(report["models"]["candidate"].keys())
    print("\n=== 并排对比（baseline -> candidate）===")
    print(f"{'集合':<16}{'模型':<10}{'P':>8}{'R':>8}{'mAP50':>8}{'mAP75':>8}{'mAP50-95':>10}")
    for k in names:
        for mn in ("baseline", "candidate"):
            if mn not in report["models"]:
                continue
            m = report["models"][mn][k]
            if k.startswith("real_test"):
                print(f"{k:<16}{mn:<10}  检出 {m['det_total']:>2}/{m['images']} 张有检出 {m['images_with_det']:>2}  "
                      f"均最高置信 {m['mean_max_conf']:.4f}")
            else:
                print(f"{k:<16}{mn:<10}{m['precision']:>8.4f}{m['recall']:>8.4f}"
                      f"{m['map50']:>8.4f}{m['map75']:>8.4f}{m['map50_95']:>10.4f}")
    print(f"\n[输出] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
