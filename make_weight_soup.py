# -*- coding: utf-8 -*-
"""模型权重融合（model soup）：在 v1 与温和增强权重间线性插值，寻找兼顾异色与真实场景的折中。

用法：
    python make_weight_soup.py --alphas 0.25,0.5,0.75
输出：
    models/soups/soup_a0.15.pt ...
    models/soup_eval.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from config import PROJECT_ROOT, YOLO26_REPO
from evaluate_aug import (
    EXT_YAML, ORIG_YAML, _real_test, _val,
)
from ultralytics import YOLO  # noqa: E402

if YOLO26_REPO.exists():
    sys.path.insert(0, str(YOLO26_REPO))

COLOR_MILD_YAML = PROJECT_ROOT / "dataset_aug_mild" / "val_color_mild.yaml"
COLOR_STRONG_YAML = PROJECT_ROOT / "dataset_aug" / "val_color.yaml"

BASELINE_REF = {
    "orig@512": 0.9254, "color_mild@512": 0.7303, "color_strong@512": 0.6166,
    "ext_val@640": 0.4839, "ext_test@640": 0.4597, "real_test@512_det": 34,
}


def build_soup(base: Path, cand: Path, alpha: float, out: Path) -> None:
    """out = (1-alpha) * base + alpha * cand（同架构权重逐参数线性插值）"""
    m0 = YOLO(str(base))
    m1 = YOLO(str(cand))
    sd0 = m0.model.state_dict()
    sd1 = m1.model.state_dict()
    if set(sd0.keys()) != set(sd1.keys()):
        raise ValueError("两个权重结构不一致，无法融合")
    merged = {}
    for k, v in sd0.items():
        merged[k] = ((1.0 - alpha) * v.float() + alpha * sd1[k].float()).to(v.dtype)
    m0.model.load_state_dict(merged)
    out.parent.mkdir(parents=True, exist_ok=True)
    m0.save(str(out))
    del m0, m1, sd0, sd1, merged
    torch.cuda.empty_cache()


def quick_eval(weights: Path, tag: str) -> dict:
    m = YOLO(str(weights))
    r = {
        "orig@512": _val(m, ORIG_YAML, "val", 512, f"soup_{tag}_orig_512")["map50_95"],
        "color_mild@512": _val(m, COLOR_MILD_YAML, "val", 512, f"soup_{tag}_cmild_512")["map50_95"],
        "color_strong@512": _val(m, COLOR_STRONG_YAML, "val", 512, f"soup_{tag}_cstrong_512")["map50_95"],
        "ext_val@640": _val(m, EXT_YAML, "val", 640, f"soup_{tag}_ext_val_640")["map50_95"],
        "ext_test@640": _val(m, EXT_YAML, "test", 640, f"soup_{tag}_ext_test_640")["map50_95"],
        "real_test@512_det": _real_test(m, 512, 0.25, f"soup_{tag}_rt_512")["det_total"],
    }
    r["joint"] = round(0.5 * r["ext_val@640"] + 0.25 * r["orig@512"] + 0.25 * r["color_mild@512"], 6)
    del m
    torch.cuda.empty_cache()
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description="v1 与温和增强权重融合评估")
    ap.add_argument("--base", default=str(PROJECT_ROOT / "models" / "best.pt"))
    ap.add_argument("--cand", default=str(PROJECT_ROOT / "models" / "best_finetune_aug_mild.pt"))
    ap.add_argument("--alphas", default="0.25,0.5,0.75", help="候选权重占比，逗号分隔")
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "models" / "soups"))
    ap.add_argument("--out-json", default=str(PROJECT_ROOT / "models" / "soup_eval.json"))
    args = ap.parse_args()

    base = Path(args.base)
    cand = Path(args.cand)
    out_dir = Path(args.out_dir)
    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    report = {"base": str(base), "cand": str(cand), "baseline_ref": BASELINE_REF, "soups": {}}
    print(f"[融合] base={base.name}  cand={cand.name}", flush=True)
    print("[参照] " + "  ".join(f"{k}={v}" for k, v in BASELINE_REF.items()), flush=True)
    for a in alphas:
        tag = f"a{a:g}"
        out = out_dir / f"soup_{tag}.pt"
        t = time.time()
        build_soup(base, cand, a, out)
        r = quick_eval(out, tag)
        r["file"] = str(out)
        report["soups"][tag] = r
        print(f"  [{tag}] " + "  ".join(f"{k}={v}" for k, v in r.items() if k != "file")
              + f"  ({time.time()-t:.1f}s)", flush=True)
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[输出] {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
