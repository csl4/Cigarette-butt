# -*- coding: utf-8 -*-
"""三模型权重融合搜索：v1 + v2 + 温和增强，寻找兼顾异色与真实场景的折中。

out = w1 * best_v1.pt + w2 * best_finetune_v2.pt + w3 * best_finetune_aug_mild.pt
（三者均为 YOLO26n 单类同架构，逐参数线性插值；w1 + w2 + w3 = 1）

用法：
    python make_weight_soup3.py
    python make_weight_soup3.py --combos "0.55/0.20/0.25,0.35/0.40/0.25"
输出：
    models/soup3_eval.json          全部组合的统一口径指标
    models/soup3_best.pt            综合最优组合（仅保存一份，不堆积候选文件）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from ultralytics import YOLO  # noqa: E402

from config import PROJECT_ROOT, YOLO26_REPO
from evaluate_aug import EXT_YAML, ORIG_YAML, _real_test, _val
from make_weight_soup import COLOR_MILD_YAML, COLOR_STRONG_YAML, quick_eval

if YOLO26_REPO.exists():
    sys.path.insert(0, str(YOLO26_REPO))

DEFAULT_COMBOS = [
    "0.55/0.20/0.25",
    "0.35/0.40/0.25",
    "0.15/0.60/0.25",
    "0.60/0.20/0.20",
    "0.40/0.40/0.20",
    "0.65/0.25/0.10",
    "0.45/0.45/0.10",
    "0.25/0.50/0.25",
    "0.55/0.35/0.10",
    "0.35/0.35/0.30",
]


def load_state(path: Path) -> dict:
    m = YOLO(str(path))
    sd = {k: v.detach().clone() for k, v in m.model.state_dict().items()}
    del m
    torch.cuda.empty_cache()
    return sd


def build_soup3(template: YOLO, states: list[dict], weights: tuple[float, float, float], out: Path) -> None:
    keys = set(states[0].keys())
    for sd in states[1:]:
        if set(sd.keys()) != keys:
            raise ValueError("权重结构不一致，无法融合")
    merged = {}
    for k, v0 in states[0].items():
        acc = weights[0] * v0.float()
        for i in range(1, 3):
            acc = acc + weights[i] * states[i][k].float()
        merged[k] = acc.to(v0.dtype)
    template.model.load_state_dict(merged)
    out.parent.mkdir(parents=True, exist_ok=True)
    template.save(str(out))
    del merged
    torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser(description="v1 + v2 + 温和增强 三模型融合搜索")
    ap.add_argument("--w1", default=str(PROJECT_ROOT / "models" / "best_v1.pt"))
    ap.add_argument("--w2", default=str(PROJECT_ROOT / "models" / "best_finetune_v2.pt"))
    ap.add_argument("--w3", default=str(PROJECT_ROOT / "models" / "best_finetune_aug_mild.pt"))
    ap.add_argument("--deploy", default=str(PROJECT_ROOT / "models" / "best.pt"), help="当前部署权重，作为同口径参照")
    ap.add_argument("--combos", default=",".join(DEFAULT_COMBOS), help="w1/w2/w3 组合，逗号分隔")
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "models" / "soups3"))
    ap.add_argument("--out-json", default=str(PROJECT_ROOT / "models" / "soup3_eval.json"))
    ap.add_argument("--best-out", default=str(PROJECT_ROOT / "models" / "soup3_best.pt"))
    args = ap.parse_args()

    paths = [Path(args.w1), Path(args.w2), Path(args.w3)]
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(p)
    states = [load_state(p) for p in paths]
    template = YOLO(str(paths[0]))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "_candidate.pt"

    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "components": {f"w{i+1}": str(p) for i, p in enumerate(paths)},
        "deploy_ref": None,
        "combos": {},
    }

    # 当前部署权重作为同口径参照
    t = time.time()
    dep = quick_eval(Path(args.deploy), "s3_deploy")
    report["deploy_ref"] = dep
    print("[参照 当前部署] " + "  ".join(f"{k}={v}" for k, v in dep.items()) + f"  ({time.time()-t:.1f}s)", flush=True)

    combos = [tuple(float(x) for x in c.split("/")) for c in args.combos.split(",") if c.strip()]
    for w in combos:
        if abs(sum(w) - 1.0) > 1e-6:
            raise ValueError(f"权重和必须为 1：{w}")
        tag = "w" + "_".join(f"{x:.2f}" for x in w)
        t = time.time()
        build_soup3(template, states, w, tmp)
        r = quick_eval(tmp, tag)
        report["combos"][tag] = {"weights": list(w), **r}
        print(f"  [{tag}] " + "  ".join(f"{k}={v}" for k, v in r.items()) + f"  ({time.time()-t:.1f}s)", flush=True)

    # 选出「外部与强异色都不退化、原始尽量保住」的最优组合；若无则按联合分最高
    dep_ref = report["deploy_ref"]
    safe = []
    for tag, r in report["combos"].items():
        if (r["ext_val@640"] >= dep_ref["ext_val@640"] - 0.005
                and r["color_strong@512"] >= dep_ref["color_strong@512"] - 0.002
                and r["orig@512"] >= dep_ref["orig@512"] - 0.015):
            safe.append((r["joint"], tag, r))
    if safe:
        best_joint, best_tag, best_r = max(safe, key=lambda x: x[0])
        criterion = "safe(外部/异色不退化)"
    else:
        best_tag = max(report["combos"], key=lambda k: report["combos"][k]["joint"])
        best_r = report["combos"][best_tag]
        criterion = "joint_max(无完全不退化组合)"
    report["best"] = {"tag": best_tag, "criterion": criterion, "weights": best_r["weights"], "metrics": best_r}
    best_out = Path(args.best_out)
    build_soup3(template, states, tuple(best_r["weights"]), best_out)
    report["best"]["file"] = str(best_out)
    tmp.unlink(missing_ok=True)

    out_json = Path(args.out_json)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[最优 {criterion}] {best_tag} {best_r}", flush=True)
    print(f"[输出] {best_out} / {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
