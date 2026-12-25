# -*- coding: utf-8 -*-
"""合并网络公开的真实烟头数据集，在原始 dataset/ 基础上构建微调数据集。

原则：
- 只使用真实拍摄照片（不做任何生成/合成）；TACO、Kaggle 公开数据均为真实照片
- 原始 dataset/images/{train,val} 保持不变，微调训练集 = 原始 train + 外部 train
- 原始 val 始终作为主验证集（与微调前的指标可直接对比）；外部数据自带 val/test 另作外部评测
- 去重：与原始数据 dHash 距离 <= 6 的外部图片会被剔除（防止测试集泄漏）；外部数据之间 dHash <= 4 的重复也剔除

数据来源（详见 dataset_external/SOURCES.md）：
1. TACO（Trash Annotations in Context，pedropro/TACO）官方标注中的 Cigarette 类别
2. Kaggle: eyadamin1233/cigarettes-butts-yolov8-dataset（Roboflow 导出，CC BY 4.0）
3. Kaggle: lorinc/butt-field-2026-10-01（街头手标照片，CC BY 4.0；train 87 / val 19 / test 19；原图 4000×1800 / 1800×4000 按 3×2 或 2×3 切成小块）

用法：
    python prepare_finetune_data.py            # 增量/重建外部数据（会清空 dataset_external）
    python prepare_finetune_data.py --keep     # 保留已生成的 dataset_external（只重建 yaml/list）
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from config import DATA_YAML, PROJECT_ROOT

EXT_ROOT = Path(os.getenv("CIG_EXT_ROOT", r"E:\582104430\_external_data"))
OUT_DIR = PROJECT_ROOT / "dataset_external"
ORIG_TRAIN_IMAGES = PROJECT_ROOT / "dataset" / "images" / "train"
ORIG_VAL_IMAGES = PROJECT_ROOT / "dataset" / "images" / "val"

TACO_DIR = EXT_ROOT / "taco"
EYAD_DIR = EXT_ROOT / "kaggle" / "eyadamin" / "Cigarettesbutts"
LORINC_DIR = EXT_ROOT / "kaggle" / "lorinc"

DEDUP_ORIG_MAX = 6  # 与原始数据的 dHash 距离 <= 6 视为重复（排除测试集泄漏）
DEDUP_EXT_MAX = 4   # 外部数据之间的重复阈值
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------------------
# 感知哈希去重
# ---------------------------------------------------------------------------
def dhash_pil(im: Image.Image, size: int = 8) -> int:
    g = im.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    px = g.tobytes()
    bits = 0
    for r in range(size):
        base = r * (size + 1)
        for c in range(size):
            if px[base + c] > px[base + c + 1]:
                bits |= 1 << (r * size + c)
    return bits


def dhash_file(path: Path) -> int:
    with Image.open(path) as im:
        return dhash_pil(im)


def mindists(bits: int, table: np.ndarray) -> int:
    if table.size == 0:
        return 64
    x = np.bitwise_xor(table, np.uint64(bits))
    arr = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
    return int(arr.min())


# ---------------------------------------------------------------------------
# 通用保存
# ---------------------------------------------------------------------------
def prepare_empty(out_root: Path) -> None:
    if out_root.exists():
        shutil.rmtree(out_root)
    for split in ("train", "val", "test"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)


def save_image(src: Image.Image | Path, dst: Path, max_side: int | None = None, quality: int = 92) -> None:
    """统一保存为 RGB JPEG；过大的图等比缩小到 max_side 以内。"""
    if isinstance(src, Path) and max_side is None:
        shutil.copyfile(src, dst)
        return
    if isinstance(src, Path):
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            save_image(im, dst, max_side=max_side, quality=quality)
        return
    im = src.convert("RGB")
    if max_side and max(im.size) > max_side:
        scale = max_side / float(max(im.size))
        im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.Resampling.LANCZOS)
    im.save(dst, format="JPEG", quality=quality)


def fmt_box_xyxy(x1: float, y1: float, x2: float, y2: float) -> str | None:
    """归一化 xyxy -> YOLO `0 cx cy w h`；退化/越界框返回 None。"""
    x1, x2 = sorted((max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))))
    y1, y2 = sorted((max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))))
    w, h = x2 - x1, y2 - y1
    if w <= 1e-4 or h <= 1e-4 or w * h < 2e-5:
        return None
    return f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {w:.6f} {h:.6f}"


def write_label(dst: Path, lines: list[str]) -> None:
    dst.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


class Builder:
    def __init__(self) -> None:
        self.orig_hash = np.array(
            [dhash_file(Path(p)) for p in sorted(glob.glob(str(ORIG_TRAIN_IMAGES / "*"))) + sorted(glob.glob(str(ORIG_VAL_IMAGES / "*")))],
            dtype=np.uint64,
        )
        self.ext_hashes: list[int] = []
        self.rows: list[dict] = []
        self.stats: Counter = Counter()
        self.dup_orig: list[str] = []
        self.dup_ext: list[str] = []

    def accept(self, im: Image.Image | Path, tag: str, check_ext: bool = True) -> tuple[bool, int | None]:
        """返回 (是否接收, dhash)；同时做原始集 / 外部集去重。"""
        try:
            bits = dhash_pil(im) if isinstance(im, Image.Image) else dhash_file(im)
        except Exception:
            self.stats["unreadable"] += 1
            return False, None
        if mindists(bits, self.orig_hash) <= DEDUP_ORIG_MAX:
            self.dup_orig.append(tag)
            self.stats["dup_original"] += 1
            return False, bits
        if check_ext and self.ext_hashes and mindists(bits, np.array(self.ext_hashes, dtype=np.uint64)) <= DEDUP_EXT_MAX:
            self.dup_ext.append(tag)
            self.stats["dup_external"] += 1
            return False, bits
        if check_ext:
            self.ext_hashes.append(bits)
        return True, bits

    def add(self, split: str, src_img: Path, img_name: str, lines: list[str], source: str, origin: str,
            license_: str, max_side: int | None = None, copy_raw: bool = False, extra: str = "",
            check_ext: bool = True, img_obj: Image.Image | None = None) -> bool:
        img_dst = OUT_DIR / "images" / split / img_name
        if img_obj is not None:
            ok, _ = self.accept(img_obj, f"{img_name} <- {src_img}", check_ext=check_ext)
            if not ok:
                return False
            save_image(img_obj, img_dst, max_side=max_side)
        else:
            with Image.open(src_img) as im:
                im.load()
                ok, _ = self.accept(im, f"{img_name} <- {src_img}", check_ext=check_ext)
                if not ok:
                    return False
                if copy_raw and max_side is None:
                    shutil.copyfile(src_img, img_dst)
                else:
                    save_image(im, img_dst, max_side=max_side)
        write_label(OUT_DIR / "labels" / split / (Path(img_name).stem + ".txt"), lines)
        self.rows.append(
            {
                "split": split, "image": f"images/{split}/{img_name}", "source": source, "origin": origin,
                "license": license_, "boxes": len(lines), "note": extra,
            }
        )
        self.stats[f"{source}:{split}:images"] += 1
        self.stats[f"{source}:{split}:boxes"] += len(lines)
        return True


# ---------------------------------------------------------------------------
# 1) TACO 官方标注（Cigarette 类别 id=59）
# ---------------------------------------------------------------------------
def build_taco(b: Builder) -> None:
    ann_file = TACO_DIR / "annotations.json"
    img_dir = TACO_DIR / "images"
    if not ann_file.exists() or not img_dir.exists():
        print("[跳过] TACO 数据不存在")
        return
    data = json.loads(ann_file.read_text(encoding="utf-8"))
    images = {im["id"]: im for im in data["images"]}
    cats = {c["id"]: c["name"] for c in data["categories"]}
    cig_id = next(cid for cid, name in cats.items() if name == "Cigarette")
    by_img: dict[int, list[dict]] = {}
    for a in data["annotations"]:
        if a["category_id"] == cig_id:
            by_img.setdefault(a["image_id"], []).append(a)

    kept = dropped = 0
    for iid in sorted(by_img):
        meta = images[iid]
        src = img_dir / f"taco_{iid:04d}.jpg"
        if not src.exists():
            b.stats["taco:missing_file"] += 1
            continue
        ow, oh = float(meta["width"]), float(meta["height"])
        lines: list[str] = []
        for a in by_img[iid]:
            x, y, w, h = [float(v) for v in a["bbox"]]
            line = fmt_box_xyxy(x / ow, y / oh, (x + w) / ow, (y + h) / oh)
            if line:
                lines.append(line)
            else:
                dropped += 1
        if not lines:
            continue
        # 大于 1280 的原图等比压缩；640 缩略图原样复制
        with Image.open(src) as im:
            max_side = 1280 if max(im.size) > 1280 else None
        lic = f"TACO (per-image: {meta.get('license') or 'unspecified'})"
        if b.add("train", src, f"taco_{iid:04d}.jpg", lines, "TACO", meta.get("file_name", ""), lic, max_side=max_side):
            kept += 1
    print(f"[TACO] 烟头图片 {len(by_img)}，接收 {kept}，丢弃退化框 {dropped}")
    b.stats["taco:dropped_boxes"] = dropped


# ---------------------------------------------------------------------------
# 2) Kaggle eyadamin1233/cigarettes-butts-yolov8-dataset（Roboflow 导出，CC BY 4.0）
# ---------------------------------------------------------------------------
def build_eyadamin(b: Builder) -> None:
    if not EYAD_DIR.exists():
        print("[跳过] eyadamin 数据不存在")
        return
    split_map = {"train": "train", "valid": "val", "test": "test"}
    for robosplit, split in split_map.items():
        img_dir = EYAD_DIR / robosplit / "images"
        lbl_dir = EYAD_DIR / robosplit / "labels"
        if not img_dir.exists():
            continue
        kept = dropped = 0
        seq = 0
        for lbl in sorted(lbl_dir.glob("*.txt")):
            imgs = [p for p in img_dir.iterdir() if p.stem == lbl.stem and p.suffix.lower() in IMG_EXT]
            if not imgs:
                continue
            src = imgs[0]
            lines: list[str] = []
            for raw in lbl.read_text(encoding="utf-8").splitlines():
                t = raw.split()
                if not t:
                    continue
                try:
                    if len(t) == 5:  # YOLO detection: cls cx cy w h
                        cx, cy, w, h = map(float, t[1:])
                        line = fmt_box_xyxy(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
                    elif len(t) > 5 and (len(t) - 1) % 2 == 0:  # YOLO seg polygon -> AABB
                        vals = list(map(float, t[1:]))
                        xs, ys = vals[0::2], vals[1::2]
                        line = fmt_box_xyxy(min(xs), min(ys), max(xs), max(ys))
                    else:
                        line = None
                except ValueError:
                    line = None
                if line:
                    lines.append(line)
                else:
                    dropped += 1
            if not lines:
                continue
            seq += 1
            ok = b.add(split, src, f"eyad_{split}_{seq:05d}.jpg", lines, "eyadamin(Roboflow)", src.name, "CC BY 4.0",
                       copy_raw=True, extra="用户上传的真实图片+其自行增强；seg 多边形已转 AABB")
            kept += ok
        print(f"[eyadamin] {robosplit} -> {split}: 接收 {kept}，丢弃框 {dropped}")
        b.stats[f"eyadamin:{split}:dropped_boxes"] += dropped


# ---------------------------------------------------------------------------
# 3) Kaggle lorinc/butt-field-2026-10-01（街头手标，CC BY 4.0）
# ---------------------------------------------------------------------------
def build_lorinc(b: Builder) -> None:
    """街头手标照片（4000×1800 / 1800×4000）按 3×2 或 2×3 切成小块，让烟头在 640 输入下仍有足够像素。"""
    if not LORINC_DIR.exists():
        print("[跳过] lorinc 数据不存在")
        return
    split_file = LORINC_DIR / "split.json"
    if not split_file.exists():
        print("[跳过] lorinc split.json 不存在")
        return
    split_map: dict[str, str] = json.loads(split_file.read_text(encoding="utf-8"))["split"]
    labels_dir = LORINC_DIR / "labels"
    images_dir = LORINC_DIR / "images"
    stats = {"frames": 0, "tiles": 0, "empty_tiles": 0, "boxes": 0, "maybe_ignored": 0, "drop_edge_boxes": 0}
    for fid, split in split_map.items():
        if split not in ("train", "val", "test"):
            continue
        lbl_file = labels_dir / f"{fid}.json"
        img_file = images_dir / f"{fid}.png"
        if not lbl_file.exists() or not img_file.exists():
            continue
        d = json.loads(lbl_file.read_text(encoding="utf-8"))
        w, h = float(d.get("w") or 0), float(d.get("h") or 0)
        with Image.open(img_file) as im0:
            im = ImageOps.exif_transpose(im0).convert("RGB")
            w, h = float(im.width), float(im.height)
            boxes = []
            for bx in d.get("boxes", []):
                if bx.get("cls") == "butt":
                    boxes.append((float(bx["x"]), float(bx["y"]), float(bx["w"]), float(bx["h"])))
                elif bx.get("cls") == "maybe":
                    stats["maybe_ignored"] += 1
            # 难负例中心点：maybe 框 + rejected_proposals（训练集才有）
            hard_pts = []
            for bx in d.get("boxes", []):
                if bx.get("cls") == "maybe":
                    hard_pts.append((float(bx["x"]) + float(bx["w"]) / 2, float(bx["y"]) + float(bx["h"]) / 2))
            for bx in d.get("rejected_proposals", []) if split == "train" else []:
                try:
                    hard_pts.append((float(bx["x"]) + float(bx["w"]) / 2, float(bx["y"]) + float(bx["h"]) / 2))
                except (KeyError, TypeError, ValueError):
                    pass
            cols, rows = (3, 2) if w >= h else (2, 3)
            stats["frames"] += 1
            for r in range(rows):
                for c in range(cols):
                    x0, x1 = round(c * w / cols), round((c + 1) * w / cols)
                    y0, y1 = round(r * h / rows), round((r + 1) * h / rows)
                    tw, th = float(x1 - x0), float(y1 - y0)
                    lines: list[str] = []
                    for x, y, bw, bh in boxes:
                        cx, cy = x + bw / 2, y + bh / 2
                        if not (x0 <= cx < x1 and y0 <= cy < y1):
                            continue
                        ix1, iy1 = max(x0, x), max(y0, y)
                        ix2, iy2 = min(x1, x + bw), min(y1, y + bh)
                        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
                        if iw < 8 or ih < 8 or (iw * ih) / max(1.0, bw * bh) < 0.65:
                            stats["drop_edge_boxes"] += 1
                            continue
                        line = fmt_box_xyxy((ix1 - x0) / tw, (iy1 - y0) / th, (ix2 - x0) / tw, (iy2 - y0) / th)
                        if line:
                            lines.append(line)
                        else:
                            stats["drop_edge_boxes"] += 1
                    has_hard = any(x0 <= px < x1 and y0 <= py < y1 for px, py in hard_pts)
                    if split == "train" and not lines and not has_hard:
                        # 训练集丢弃既无烟头又没有难负例的纯背景小块，避免负样本过多稀释正样本
                        stats["drop_plain_empty"] = stats.get("drop_plain_empty", 0) + 1
                        continue
                    tile = im.crop((x0, y0, x1, y1))
                    name = f"lorinc_{split}_{fid}_r{r}c{c}.jpg"
                    note = f"tile {r},{c} ({cols}x{rows} 网格)；maybe 框与 rejected 难负例区域不参与标注；空标签小块为真实背景难负例"
                    if b.add(split, img_file, name, lines, "lorinc", f"{fid}.png", "CC BY 4.0",
                             extra=note, check_ext=False, img_obj=tile):
                        stats["tiles"] += 1
                        stats["boxes"] += len(lines)
                        if not lines:
                            stats["empty_tiles"] += 1
    print("[lorinc]", stats)
    b.stats["lorinc:drop_edge_boxes"] = stats["drop_edge_boxes"]
    b.stats["lorinc:maybe_ignored"] = stats["maybe_ignored"]
    b.stats["lorinc:drop_plain_empty"] = stats.get("drop_plain_empty", 0)


def finalize(b: Builder) -> None:
    # manifest
    manifest = OUT_DIR / "manifest.csv"
    with manifest.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["split", "image", "source", "origin", "license", "boxes", "note"])
        w.writeheader()
        w.writerows(b.rows)

    # 外部数据 yaml（train/val/test 都在 dataset_external 下）
    ext_yaml = OUT_DIR / "external.yaml"
    ext_yaml.write_text(
        "# 外部真实数据（仅用于微调/外部评测，不含原始课程数据集）\n"
        f"path: {OUT_DIR.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 1\n"
        "names:\n  0: cig_butt\n",
        encoding="utf-8",
    )

    # 微调数据 yaml：训练 = 原始 train + 外部 train；主验证 = 原始 val（与微调前一致）
    finetune_train_list = PROJECT_ROOT / "dataset" / "finetune_train.txt"
    lines = [str(p).replace("\\", "/") for p in sorted(ORIG_TRAIN_IMAGES.iterdir()) if p.suffix.lower() in IMG_EXT]
    lines += [str((OUT_DIR / r["image"]).resolve()).replace("\\", "/") for r in b.rows if r["split"] == "train"]
    finetune_train_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ft_yaml = PROJECT_ROOT / "dataset" / "finetune.yaml"
    ft_yaml.write_text(
        "# 微调数据配置：原始 2000 张 + 外部真实数据（TACO / Kaggle），验证集保持原始 val 200 张\n"
        f"path: {(PROJECT_ROOT / 'dataset').as_posix()}\n"
        "train: finetune_train.txt\n"
        "val: images/val\n"
        "nc: 1\n"
        "names:\n  0: cig_butt\n",
        encoding="utf-8",
    )

    # 统计
    summary = {
        "sources": {
            "TACO": {"url": "https://github.com/pedropro/TACO", "license": "TACO open licence（引用 TACO；图片含 CC / ODbL 等）"},
            "eyadamin(Roboflow)": {
                "url": "https://www.kaggle.com/datasets/eyadamin1233/cigarettes-butts-yolov8-dataset",
                "origin": "https://universe.roboflow.com/eyad-amin-ukdly/cigarettesbutts-calculator-s6w7l/dataset/1",
                "license": "CC BY 4.0（用户抓取的真实图片 + 用户自行增强）",
            },
            "lorinc": {
                "url": "https://www.kaggle.com/datasets/lorinc/butt-field-2026-10-01",
                "license": "CC BY 4.0（街头手机实拍、手工标注）",
            },
        },
        "dedup": {
            "with_original_max_hamming": DEDUP_ORIG_MAX,
            "dropped_as_original_duplicate": len(b.dup_orig),
            "dropped_as_external_duplicate": len(b.dup_ext),
        },
        "splits": {},
        "stats": dict(sorted(b.stats.items())),
    }
    for split in ("train", "val", "test"):
        imgs = sorted((OUT_DIR / "images" / split).glob("*"))
        n_boxes = 0
        for p in (OUT_DIR / "labels" / split).glob("*.txt"):
            n_boxes += sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
        by_src = Counter(r["source"] for r in b.rows if r["split"] == split)
        summary["splits"][split] = {"images": len(imgs), "boxes": n_boxes, "by_source": dict(by_src)}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 来源说明
    (OUT_DIR / "SOURCES.md").write_text(
        "# 外部真实数据来源与处理说明\n\n"
        "本目录数据全部来自网络公开的**真实拍摄照片**，未使用任何生成图像；仅用于在原始数据集上做微调。\n\n"
        "| 来源 | 获取地址 | 许可 | 处理 |\n|---|---|---|---|\n"
        "| TACO（Trash Annotations in Context） | https://github.com/pedropro/TACO （标注 data/annotations.json，图片 img.tacodataset.org） | TACO 开放数据（引用：Proença & Simões, 2020；逐图许可见 manifest） | 取 `Cigarette` 类别标注框（COCO bbox → YOLO），640 缩略图/原图>1280 时压缩 |\n"
        "| Kaggle eyadamin1233/cigarettes-butts-yolov8-dataset | https://www.kaggle.com/datasets/eyadamin1233/cigarettes-butts-yolov8-dataset （Roboflow 项目 cigarettesbutts-calculator） | CC BY 4.0（Roboflow 导出页标注） | 读取 train/valid/test 的 YOLO 框与分割多边形（多边形转外接矩形），保留原分辨率 640×640 |\n"
        "| Kaggle lorinc/butt-field-2026-10-01 | https://www.kaggle.com/datasets/lorinc/butt-field-2026-10-01 | CC BY 4.0 | 只取 `butt` 框；`maybe` 框与 `rejected_proposals` 仅作为难负例区域不写标签；4000×1800 / 1800×4000 原图按 3×2 或 2×3 切成约 1333×900 小块（否则烟头在 640 输入下只剩几像素）；训练集丢弃无目标且无难负例的纯背景小块，val/test 保留全部分块；保持官方时间分组 split |\n\n"
        "## 去重与防泄漏\n"
        f"- 与课程原始数据（dataset/images/train + val）做 64 位 dHash 比对，汉明距离 ≤ {DEDUP_ORIG_MAX} 视为重复并剔除（共剔除 {len(b.dup_orig)} 张），避免外部数据混入原始验证集。\n"
        f"- 外部数据源之间 dHash ≤ {DEDUP_EXT_MAX} 的重复图片只保留先处理的一份（共剔除 {len(b.dup_ext)} 张）。\n"
        "- 原始 `dataset/` 目录及原始 train/val/test 划分未做任何改动。\n\n"
        "## 输出结构\n"
        "- `images/{train,val,test}`、`labels/{train,val,test}`：YOLO 检测格式（单类 cig_butt，归一化 cx cy w h）\n"
        "- `manifest.csv`：逐图来源、原始文件名、许可、框数\n"
        "- `summary.json`：统计结果；`external.yaml`：外部评测用的数据配置\n\n"
        "> Kaggle 的 yunkaggler/cigarette-butts 与 GitHub CigWasteNet 经 dHash 比对与课程原始数据 100% 同源（同一批 2000+200 张图），属于重复数据，已弃用，不参与训练。\n",
        encoding="utf-8",
    )
    print(json.dumps(summary["splits"], ensure_ascii=False, indent=2))
    print("[完成] 外部数据集:", OUT_DIR)
    print("[完成] 微调配置:", ft_yaml, "| 训练列表:", finetune_train_list, f"({len(lines)} 张)")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", action="store_true", help="保留已有 dataset_external，仅重建列表与 yaml")
    args = parser.parse_args()
    if not args.keep:
        prepare_empty(OUT_DIR)
    b = Builder()
    print(f"[原始] dHash 基准 {len(b.orig_hash)} 张")
    build_taco(b)
    build_eyadamin(b)
    build_lorinc(b)
    print("[去重] 与原始重复:", len(b.dup_orig), "外部互重:", len(b.dup_ext))
    if b.dup_orig:
        print("  被剔除的原始重复示例:", b.dup_orig[:5])
    finalize(b)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
