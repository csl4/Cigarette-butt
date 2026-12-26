"""诊断当前部署模型在外部真实数据上的漏检，并按框内异色程度分桶统计。

输出：
- models/real_color_diag.json：每图每框的匹配情况与分桶统计
- dataset_real_color/hard_preview.jpg：真实难例（漏检/低置信）拼图
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent
EXT = PROJECT_ROOT / "dataset_external"
OUT = PROJECT_ROOT / "dataset_real_color"


def _read_boxes(p: Path) -> list[tuple[float, float, float, float]]:
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            out.append(tuple(float(x) for x in parts[1:5]))
        except ValueError:
            continue
    return out


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    return inter / (max(0.0, (ax2 - ax1) * (ay2 - ay1)) + max(0.0, (bx2 - bx1) * (by2 - by1)) - inter + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(PROJECT_ROOT / "models" / "best.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cand_path = OUT / "candidates.json"
    cand = {Path(r["image"]).stem: r for r in json.loads(cand_path.read_text(encoding="utf-8"))} if cand_path.exists() else {}
    model = YOLO(args.weights)
    per_image = []
    buckets = defaultdict(lambda: {"images": 0, "boxes": 0, "hit": 0, "conf_sum": 0.0})
    hard = []

    for split in args.splits.split(","):
        img_dir = EXT / "images" / split
        lbl_dir = EXT / "labels" / split
        files = sorted(p for p in img_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
        for idx, img_path in enumerate(files, 1):
            lbl = lbl_dir / f"{img_path.stem}.txt"
            gts = _read_boxes(lbl)
            if not gts:
                continue
            res = model.predict(str(img_path), imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
            # boxes.data 为 xyxy + conf + cls（绝对像素坐标）
            preds = [(float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]))
                     for x in res.boxes.data.cpu().numpy()] if res.boxes is not None else []
            iw, ih = res.orig_shape[1], res.orig_shape[0]
            pred_norm = [((x1 + x2) / 2 / iw, (y1 + y2) / 2 / ih,
                          (x2 - x1) / iw, (y2 - y1) / ih, c)
                         for x1, y1, x2, y2, c in preds]
            c = cand.get(img_path.stem, {})
            odd_ratio = c.get("odd_ratio", 0.0)
            bucket = ">=0.30" if odd_ratio >= 0.30 else "0.15~0.30" if odd_ratio >= 0.15 else "0.05~0.15" if odd_ratio >= 0.05 else "<0.05"
            buckets[bucket]["images"] += 1
            misses = []
            for gi, gt in enumerate(gts):
                best_conf = 0.0
                for pr in pred_norm:
                    if _iou(gt, pr[:4]) >= 0.5:
                        best_conf = max(best_conf, pr[4])
                hit = best_conf > 0
                buckets[bucket]["boxes"] += 1
                buckets[bucket]["hit"] += int(hit)
                buckets[bucket]["conf_sum"] += best_conf
                if not hit:
                    misses.append(gi)
            per_image.append({
                "image": str(img_path), "label": str(lbl), "split": split, "stem": img_path.stem,
                "odd_ratio": odd_ratio, "odd_hue_median": c.get("odd_hue_median"),
                "gt": len(gts), "pred": len(pred_norm), "misses": misses,
                "miss_rate": round(len(misses) / len(gts), 4),
            })
            if misses and (odd_ratio >= 0.05 or len(misses) >= 2):
                hard.append(per_image[-1])
            if idx % 400 == 0:
                print(f"  [{split}] {idx}/{len(files)}", flush=True)

    summary = {k: {"images": v["images"], "boxes": v["boxes"],
                   "recall": round(v["hit"] / max(1, v["boxes"]), 4),
                   "mean_matched_conf": round(v["conf_sum"] / max(1, v["hit"]), 4)}
               for k, v in buckets.items()}
    report = {"weights": args.weights, "imgsz": args.imgsz, "conf": args.conf,
              "buckets": summary, "per_image": per_image}
    (out_dir / "diag.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    hard.sort(key=lambda r: (-r["odd_ratio"], -r["miss_rate"]))
    (out_dir / "hard_cases.json").write_text(json.dumps(hard, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[分桶统计]", json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[难例] {len(hard)} 张（有漏检且 odd_ratio>=0.05 或漏检>=2 框）")

    top = hard[:40]
    if top:
        cols, cw, ch = 5, 260, 210
        canvas = Image.new("RGB", (cols * cw, ((len(top) + cols - 1) // cols) * ch), "white")
        d = ImageDraw.Draw(canvas)
        for i, r in enumerate(top):
            with Image.open(r["image"]) as im:
                im = im.convert("RGB")
                iw, ih = im.size
                im.thumbnail((cw - 8, ch - 28))
                ox, oy = (i % cols) * cw + 4, (i // cols) * ch + 4
                canvas.paste(im, (ox, oy))
                sx, sy = im.width / iw, im.height / ih
                for gi, box in enumerate(_read_boxes(Path(r["label"]))):
                    cx, cy, bw, bh = box
                    x1, y1 = (cx - bw / 2) * iw * sx + ox, (cy - bh / 2) * ih * sy + oy
                    x2, y2 = (cx + bw / 2) * iw * sx + ox, (cy + bh / 2) * ih * sy + oy
                    d.rectangle([x1, y1, x2, y2], outline="red" if gi in r["misses"] else "lime", width=2)
                d.text((ox, oy + ch - 26), f"odd={r['odd_ratio']:.2f} miss={len(r['misses'])}/{r['gt']} {r['stem'][:16]}", fill="black")
        canvas.save(out_dir / "hard_preview.jpg", quality=90)
        print("[预览]", out_dir / "hard_preview.jpg")


if __name__ == "__main__":
    main()
