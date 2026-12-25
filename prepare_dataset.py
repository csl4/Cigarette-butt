# -*- coding: utf-8 -*-
"""将 COCO 格式的烟头数据集转换为 YOLO 检测格式。

用法：
    python prepare_dataset.py
    python prepare_dataset.py --dataset-root "E:/.../烟头检测数据集" --fresh

处理内容：
1. 读取 train / val 的 coco_annotations.json，把 bbox [x, y, w, h] 转为
   YOLO 归一化格式：class_id cx cy w h；
2. 复制图片到 dataset/images/{train,val,test}，标签写入 dataset/labels/{train,val}；
3. real_test 无标注，作为真实场景定性测试集复制到 images/test 与 assets/samples；
4. 生成 cig_butt.yaml、statistics.json 以及标注可视化样例 docs/images/annotation_examples.jpg。
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from config import (
    CLASS_NAMES,
    DATASET_ROOT,
    DATA_YAML,
    DEFAULT_DATASET_ROOT,
    PROCESSED_DATASET_DIR,
    PROJECT_ROOT,
    SAMPLES_DIR,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_MAP = {"train": "train", "val": "val"}
# real_test 中挑选 3 张多目标、3 张单目标场景作为 WebUI 示例
SAMPLE_ALIASES = {
    "0000.JPG": "sample_01_lawn.jpg",
    "0003.JPG": "sample_02_curb.jpg",
    "0004.JPG": "sample_03_asphalt.jpg",
    "0006.JPG": "sample_04_debris.jpg",
    "0008.JPG": "sample_05_pavement.jpg",
    "0009.JPG": "sample_06_corner.jpg",
}


def find_font(size: int = 20) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """优先使用系统中文字体，保证标注预览图能正常显示中文。"""
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def convert_split(coco_json: Path, images_dir: Path, out_images: Path, out_labels: Path) -> dict:
    """转换单个 split，返回统计信息。"""
    data = json.loads(coco_json.read_text(encoding="utf-8"))
    categories = {c["id"]: c["name"] for c in data.get("categories", [])}
    # COCO category id 从 1 开始，YOLO 类别下标从 0 开始；本项目仅一个类别 cig_butt
    cat_id_to_yolo = {cid: idx for idx, cid in enumerate(sorted(categories))}
    yolo_names = {idx: categories[cid] for cid, idx in cat_id_to_yolo.items()}

    images = {img["id"]: img for img in data["images"]}
    anns_by_image: dict[int, list[dict]] = {img_id: [] for img_id in images}
    skipped = 0
    for ann in data.get("annotations", []):
        if ann.get("image_id") in anns_by_image and not ann.get("iscrowd", 0):
            anns_by_image[ann["image_id"]].append(ann)

    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    bbox_stats: list[tuple[float, float]] = []
    ann_counter: Counter = Counter()
    class_counter: Counter = Counter()
    converted = 0

    for img_id, img_info in images.items():
        file_name = img_info["file_name"]
        src = images_dir / file_name
        if not src.exists():
            # 兜底：按主文件名匹配不同扩展名
            stem = Path(file_name).stem
            matches = [p for p in images_dir.glob(stem + ".*") if p.suffix.lower() in IMAGE_EXTS]
            if not matches:
                raise FileNotFoundError(f"找不到图片: {src}")
            src = matches[0]
            file_name = src.name

        with Image.open(src) as im:
            width, height = im.size
        dst_img = out_images / file_name
        if not dst_img.exists() or src.stat().st_size != dst_img.stat().st_size:
            shutil.copy2(src, dst_img)

        lines: list[str] = []
        anns = anns_by_image.get(img_id, [])
        ann_counter[len(anns)] += 1
        for ann in anns:
            x, y, w, h = [float(v) for v in ann["bbox"]]
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(float(width), x + w), min(float(height), y + h)
            bw, bh = x2 - x1, y2 - y1
            if bw <= 1 or bh <= 1:
                skipped += 1
                continue
            cx = (x1 + x2) / 2.0 / width
            cy = (y1 + y2) / 2.0 / height
            nw, nh = bw / width, bh / height
            cls_id = cat_id_to_yolo[ann["category_id"]]
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            bbox_stats.append((bw, bh))
            class_counter[yolo_names[cls_id]] += 1

        (out_labels / f"{Path(file_name).stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        converted += 1

    ws = sorted(b[0] for b in bbox_stats)
    hs = sorted(b[1] for b in bbox_stats)
    n = max(1, len(ws))
    stats = {
        "images": converted,
        "annotations": len(bbox_stats),
        "skipped_invalid_bboxes": skipped,
        "categories": yolo_names,
        "class_distribution": dict(class_counter),
        "annotations_per_image": {str(k): v for k, v in sorted(ann_counter.items())},
        "bbox_pixels": {
            "width": {"min": ws[0] if ws else 0, "median": ws[n // 2] if ws else 0, "max": ws[-1] if ws else 0},
            "height": {"min": hs[0] if hs else 0, "median": hs[n // 2] if hs else 0, "max": hs[-1] if hs else 0},
        },
    }
    return stats


def draw_ground_truth(image_path: Path, label_path: Path, names: dict[int, str]) -> Image.Image:
    """在图片上画出 YOLO 真值框，用于标注检查。"""
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = find_font(18)
    w, h = img.size
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:])
        x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
        x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
        draw.rectangle([x1, y1, x2, y2], outline=(230, 46, 46), width=3)
        text = f"{names.get(cls_id, cls_id)}  GT"
        tb = draw.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0, y1 - th - 8)
        tx = min(max(0, x1), max(0, w - tw - 8))
        draw.rectangle([tx, ty, tx + tw + 8, ty + th + 8], fill=(230, 46, 46))
        draw.text((tx + 4, ty + 2), text, fill=(255, 255, 255), font=font)
    return img


def make_annotation_preview(split_stats: dict, names: dict[int, str], out_file: Path) -> None:
    """从 train/val 各取 2 张，拼接 2x2 标注检查图。"""
    rng = random.Random(42)
    picks: list[tuple[Path, Path]] = []
    for split, count in (("train", 2), ("val", 2)):
        imgs = sorted((PROCESSED_DATASET_DIR / "images" / split).glob("*"))
        labels = [PROCESSED_DATASET_DIR / "labels" / split / f"{p.stem}.txt" for p in imgs]
        valid = [(p, l) for p, l in zip(imgs, labels) if l.exists()]
        picks.extend(rng.sample(valid, min(count, len(valid))))

    cell = 512
    grid = Image.new("RGB", (cell * 2, cell * 2), (20, 24, 36))
    draw = ImageDraw.Draw(grid)
    small = find_font(20)
    for idx, (img_path, label_path) in enumerate(picks[:4]):
        panel = draw_ground_truth(img_path, label_path, names).resize((cell, cell), Image.Resampling.LANCZOS)
        gx, gy = (idx % 2) * cell, (idx // 2) * cell
        grid.paste(panel, (gx, gy))
        split = img_path.parent.name
        tag = f"{split} / 真值标注"
        tb = draw.textbbox((0, 0), tag, font=small)
        tag_w = tb[2] - tb[0] + 20
        draw.rectangle([gx + 10, gy + 10, gx + 10 + tag_w, gy + 44], fill=(15, 20, 30))
        draw.text((gx + 20, gy + 15), tag, fill=(255, 255, 255), font=small)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_file, quality=92)
    print(f"[预览] 标注检查图已保存: {out_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="烟头 COCO 数据集转 YOLO 格式")
    parser.add_argument("--dataset-root", type=str, default=str(DATASET_ROOT))
    parser.add_argument("--fresh", action="store_true", help="清空已生成的 images/labels 后重建")
    args = parser.parse_args()

    root = Path(args.dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"数据集目录不存在: {root}")

    if args.fresh:
        for sub in ("images", "labels"):
            target = PROCESSED_DATASET_DIR / sub
            if target.exists():
                shutil.rmtree(target)

    all_stats: dict = {
        "source_dataset": str(root),
        "format": "YOLO detection (class cx cy w h, normalized)",
        "splits": {},
    }

    for split, out_name in SPLIT_MAP.items():
        coco_json = root / split / "coco_annotations.json"
        images_dir = root / split / "images"
        print(f"[转换] {split}: {coco_json}")
        stats = convert_split(
            coco_json,
            images_dir,
            PROCESSED_DATASET_DIR / "images" / out_name,
            PROCESSED_DATASET_DIR / "labels" / out_name,
        )
        all_stats["splits"][out_name] = stats
        print(
            f"        图片 {stats['images']} 张 / 标注 {stats['annotations']} 个 / "
            f"类别 {stats['class_distribution']} / 跳过异常框 {stats['skipped_invalid_bboxes']}"
        )

    # real_test：无标注，作为真实场景测试集 + WebUI 示例图
    real_test = root / "real_test"
    test_out = PROCESSED_DATASET_DIR / "images" / "test"
    test_out.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    test_files = sorted(p for p in real_test.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    for p in test_files:
        dst = test_out / p.name
        if not dst.exists() or p.stat().st_size != dst.stat().st_size:
            shutil.copy2(p, dst)
        shutil.copy2(p, SAMPLES_DIR / p.name)
        if p.name in SAMPLE_ALIASES:
            shutil.copy2(p, SAMPLES_DIR / SAMPLE_ALIASES[p.name])
    all_stats["splits"]["test"] = {
        "images": len(test_files),
        "annotations": 0,
        "note": "real_test 真实场景图片，无公开标注，仅用于定性测试与 WebUI 示例",
    }
    print(f"[复制] real_test: {len(test_files)} 张 -> images/test 与 assets/samples")

    # 数据配置 YAML（绝对路径，避免不同工作目录导致找不到数据）
    data_yaml = "\n".join(
        [
            "# 烟头检测数据集（由 prepare_dataset.py 自动生成）",
            f"path: {PROCESSED_DATASET_DIR.as_posix()}",
            "train: images/train",
            "val: images/val",
            "test: images/test",
            "",
            "nc: 1",
            "names:",
            "  0: cig_butt",
            "",
        ]
    )
    DATA_YAML.write_text(data_yaml, encoding="utf-8")
    all_stats["yaml"] = str(DATA_YAML)

    # 样本总量核对
    total_labeled = sum(
        all_stats["splits"][s]["images"] for s in ("train", "val")
    )
    all_stats["total_labeled_images"] = total_labeled
    all_stats["total_annotations"] = sum(
        all_stats["splits"][s]["annotations"] for s in ("train", "val")
    )
    stats_file = PROCESSED_DATASET_DIR / "statistics.json"
    stats_file.write_text(json.dumps(all_stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # 标注检查图
    names = {0: CLASS_NAMES[0]}
    make_annotation_preview(
        all_stats["splits"], names, PROJECT_ROOT / "docs" / "images" / "annotation_examples.jpg"
    )

    print("\n=== 数据集转换完成 ===")
    print(f"YAML      : {DATA_YAML}")
    print(f"统计文件  : {stats_file}")
    print(f"有标注图片: {total_labeled} 张，标注框 {all_stats['total_annotations']} 个")
    print(f"类别      : {names}")


if __name__ == "__main__":
    main()
