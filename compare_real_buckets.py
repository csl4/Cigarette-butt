# -*- coding: utf-8 -*-
"""对比两个权重在外部真实数据上的异色分桶召回（IoU0.5 / conf 0.25 口径）。

用法：
    python compare_real_buckets.py --old dataset_real_color/diag.json --new dataset_real_color/eval_realcolor/diag.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def summarize(d: dict) -> dict:
    buckets = defaultdict(lambda: {"images": 0, "boxes": 0, "hit": 0, "conf_sum": 0.0})
    for r in d["per_image"]:
        odd = r.get("odd_ratio", 0.0)
        key = ">=0.30" if odd >= 0.30 else "0.15~0.30" if odd >= 0.15 else "0.05~0.15" if odd >= 0.05 else "<0.05"
        b = buckets[key]
        b["images"] += 1
        b["boxes"] += r["gt"]
        b["hit"] += r["gt"] - len(r["misses"])
    out = {}
    for k, b in buckets.items():
        out[k] = {"images": b["images"], "boxes": b["boxes"],
                  "recall": round(b["hit"] / max(1, b["boxes"]), 4)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    old = summarize(json.loads(Path(args.old).read_text(encoding="utf-8")))
    new = summarize(json.loads(Path(args.new).read_text(encoding="utf-8")))
    keys = ["<0.05", "0.05~0.15", "0.15~0.30", ">=0.30"]
    rows = []
    print(f"{'桶(odd_ratio)':>14} {'框数':>6} {'旧召回':>8} {'新召回':>8} {'变化':>8}")
    for k in keys:
        o, n = old.get(k), new.get(k)
        if not o or not n:
            continue
        delta = round(n["recall"] - o["recall"], 4)
        rows.append({"bucket": k, "boxes": o["boxes"], "old_recall": o["recall"], "new_recall": n["recall"], "delta": delta})
        print(f"{k:>14} {o['boxes']:>6} {o['recall']:>8.4f} {n['recall']:>8.4f} {delta:>+8.4f}")
    if args.out:
        Path(args.out).write_text(json.dumps({"old": args.old, "new": args.new, "buckets": rows}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
