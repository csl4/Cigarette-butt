"""从外部真实数据中筛选真实存在的「非典型颜色烟头」样本（带原始标注）。

原理：按标注框裁剪中心区域，统计明显偏离常规烟头（橙/棕/黄/灰/白）的色相像素占比：
- 常规滤嘴/烟纸：H≈5~40（橙棕黄）或低饱和灰白黑（S<70）
- 异色：S>=70 且 H>=45 或 H<=3（绿 / 青 / 蓝 / 紫 / 品红 / 红）

用法：
    python select_real_color_samples.py --odd-ratio 0.15 --preview-top 40
    python select_real_color_samples.py --odd-ratio 0.10 --include-val-test
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent
EXT = PROJECT_ROOT / "dataset_external"
OUT = PROJECT_ROOT / "dataset_real_color"


def _read_boxes(p: Path) -> list[tuple[float, float, float, float]]:
    if not p.exists():
        return []
    boxes = []
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            boxes.append(tuple(float(x) for x in parts[1:5]))
        except ValueError:
            continue
    return boxes


def _box_color_stats(bgr: np.ndarray, box: tuple[float, float, float, float]) -> dict:
    h, w = bgr.shape[:2]
    cx, cy, bw, bh = box
    x1 = max(0, int((cx - bw / 2) * w))
    y1 = max(0, int((cy - bh / 2) * h))
    x2 = min(w, int((cx + bw / 2) * w))
    y2 = min(h, int((cy + bh / 2) * h))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return {}
    # 中心 70% 区域，降低背景干扰
    mx = (x2 - x1) * 0.15
    my = (y2 - y1) * 0.15
    crop = bgr[int(y1 + my):int(y2 - my), int(x1 + mx):int(x2 - mx)]
    if crop.size == 0:
        return {}
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    # 明显偏离橙棕黄 / 灰白黑的色相
    odd = (ss >= 70) & ((hh >= 45) | (hh <= 3))
    odd_ratio = float(odd.mean()) if odd.size else 0.0
    # 高饱和暖色（深红/暗棕/黑化）另记
    dark = float((vv < 75).mean()) if vv.size else 0.0
    sat = float(ss.mean()) if ss.size else 0.0
    odd_hues = hh[odd]
    return {
        "odd_ratio": round(odd_ratio, 4),
        "odd_hue_median": round(float(np.median(odd_hues)), 1) if odd_hues.size else None,
        "dark_ratio": round(dark, 4),
        "sat_mean": round(sat, 1),
        "crop_size": [int(crop.shape[1]), int(crop.shape[0])],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--odd-ratio", type=float, default=0.15, help="框内异色像素占比阈值")
    ap.add_argument("--include-val-test", action="store_true", help="同时扫描 val/test（默认仅 train 用于训练）")
    ap.add_argument("--preview-top", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    splits = ["train", "val", "test"] if args.include_val_test else ["train"]
    rows = []
    all_stats = []
    for split in splits:
        img_dir = EXT / "images" / split
        lbl_dir = EXT / "labels" / split
        for img_path in sorted(img_dir.glob("*")):
            if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            boxes = _read_boxes(lbl_dir / f"{img_path.stem}.txt")
            if not boxes:
                continue
            try:
                with Image.open(img_path) as im:
                    bgr = np.asarray(im.convert("RGB"))[:, :, ::-1].copy()
            except Exception:
                continue
            best = None
            box_stats = []
            for bi, box in enumerate(boxes):
                st = _box_color_stats(bgr, box)
                if not st:
                    continue
                st["box_index"] = bi
                box_stats.append(st)
                if best is None or st["odd_ratio"] > best["odd_ratio"]:
                    best = st
            if best is None:
                continue
            all_stats.append(best["odd_ratio"])
            if best["odd_ratio"] >= args.odd_ratio:
                rows.append({
                    "image": str(img_path),
                    "label": str(lbl_dir / f"{img_path.stem}.txt"),
                    "split": split,
                    "stem": img_path.stem,
                    "boxes": len(boxes),
                    "odd_ratio": best["odd_ratio"],
                    "odd_hue_median": best["odd_hue_median"],
                    "dark_ratio": best["dark_ratio"],
                    "sat_mean": best["sat_mean"],
                    "box_stats": box_stats,
                })

    rows.sort(key=lambda r: (-r["odd_ratio"], r["stem"]))
    print(f"[筛选] 共分析 {len(all_stats)} 个标注框，阈值 odd_ratio>={args.odd_ratio} 命中 {len(rows)} 张图")
    if all_stats:
        arr = np.array(all_stats)
        for q in (50, 75, 90, 95, 99):
            print(f"  P{q}: {np.percentile(arr, q):.4f}")

    OUT.mkdir(exist_ok=True)
    (OUT / "candidates.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT / "candidates.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "split", "boxes", "odd_ratio", "odd_hue_median", "dark_ratio", "sat_mean"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})

    # 预览拼图：取 top 与随机样本，画框并标 odd_ratio
    top = rows[:min(args.preview_top, len(rows))]
    if top:
        cols, cw, ch = 5, 260, 210
        lines = (len(top) + cols - 1) // cols
        canvas = Image.new("RGB", (cols * cw, lines * ch), "white")
        d = ImageDraw.Draw(canvas)
        for i, r in enumerate(top):
            with Image.open(r["image"]) as im:
                im = im.convert("RGB")
                iw, ih = im.size
                im.thumbnail((cw - 8, ch - 28))
                ox = (i % cols) * cw + 4
                oy = (i // cols) * ch + 4
                canvas.paste(im, (ox, oy))
                sx, sy = im.width / iw, im.height / ih
                for box in _read_boxes(Path(r["label"])):
                    cx, cy, bw, bh = box
                    x1, y1 = (cx - bw / 2) * iw * sx + ox, (cy - bh / 2) * ih * sy + oy
                    x2, y2 = (cx + bw / 2) * iw * sx + ox, (cy + bh / 2) * ih * sy + oy
                    d.rectangle([x1, y1, x2, y2], outline="red", width=2)
                d.text((ox, oy + ch - 26), f"{r['odd_ratio']:.2f} h={r['odd_hue_median']} {r['split'][:3]} {r['stem'][:14]}", fill="black")
        prev = OUT / "real_color_preview.jpg"
        canvas.save(prev, quality=90)
        print(f"[预览] {prev}（{len(top)} 张）")


if __name__ == "__main__":
    main()
