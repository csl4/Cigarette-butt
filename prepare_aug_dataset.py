# -*- coding: utf-8 -*-
"""原始数据离线数据增强（面向“颜色与常规香烟差异较大的烟头”检测）。

只改像素不改标注：标签复制自原图（框位置不变），几何增强（旋转 / 平移裁剪 / 缩放 / 马赛克 / mixup）交给训练时的
ultralytics 增强参数完成；本脚本负责 YOLO 参数覆盖不到的**颜色与画质**维度：

每张原始 train 图生成 1 张增强副本（共 2000 张，与原图 1:1 混合成 4000 张训练集）：
  - 全局色相旋转（±）、饱和度 / 亮度 / 对比度扰动
  - 烟头目标框区域「异色改色」：在标注框内做强色相偏移 + 饱和度提升 + 明度微调（模拟蓝/绿/紫/黄等非典型颜色烟头）
  - 锐化（Unsharp / Sharpness 提升）或轻微高斯模糊（低清晰度场景）
  - 小概率灰度化、反相、高斯噪声、JPEG 再压缩
另生成 `val_color`：对原始 val 200 张做固定色相偏移 + 框内改色（标签不变），用于评估“异色烟头”鲁棒性。

输出：
    dataset_aug/images/train_aug/00000000.jpg ...   （2000 张增强图）
    dataset_aug/labels/train_aug/00000000.txt ...   （原标签副本）
    dataset_aug/images/val_color/00000000.jpg ...   （200 张异色验证图，标签同 dataset/labels/val）
    dataset_aug/train_aug.txt                       （4000 行训练列表：原始 2000 绝对路径 + 增强 2000 绝对路径）
    dataset_aug/aug.yaml                            （训练配置：train=列表，val=原始 val）
    dataset_aug/summary.json                        （增强统计）

用法：
    python prepare_aug_dataset.py
    python prepare_aug_dataset.py --copies 1 --seed 42
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_IMAGES = PROJECT_ROOT / "dataset" / "images" / "train"
SRC_LABELS = PROJECT_ROOT / "dataset" / "labels" / "train"
VAL_IMAGES = PROJECT_ROOT / "dataset" / "images" / "val"
VAL_LABELS = PROJECT_ROOT / "dataset" / "labels" / "val"
OUT_DIR = PROJECT_ROOT / "dataset_aug"
OUT_TRAIN_IMAGES = OUT_DIR / "images" / "train_aug"
OUT_TRAIN_LABELS = OUT_DIR / "labels" / "train_aug"
OUT_VAL_IMAGES = OUT_DIR / "images" / "val_color"
OUT_VAL_LABELS = OUT_DIR / "labels" / "val_color"


def _read_boxes(label_path: Path) -> list[tuple[float, float, float, float]]:
    """读取 YOLO 标签的归一化框 (cx, cy, w, h)。"""
    boxes: list[tuple[float, float, float, float]] = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) >= 5:
            try:
                boxes.append((float(p[1]), float(p[2]), float(p[3]), float(p[4])))
            except ValueError:
                continue
    return boxes


def _hsv_shift(pil: Image.Image, dh: float = 0.0, smul: float = 1.0, vmul: float = 1.0) -> Image.Image:
    """全局 HSV 调整：dh 为色相偏移（0~1 归一化，0.5=180°），smul/vmul 为饱和度/明度倍率。"""
    rgb = np.asarray(pil.convert("RGB"), dtype=np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)  # H:0~179, S/V:0~255
    if dh:
        hsv[..., 0] = (hsv[..., 0] + dh * 180.0) % 180.0
    if smul != 1.0:
        hsv[..., 1] = np.clip(hsv[..., 1] * smul, 0, 255)
    if vmul != 1.0:
        hsv[..., 2] = np.clip(hsv[..., 2] * vmul, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return Image.fromarray(out, "RGB")


def _recolor_boxes(pil: Image.Image, boxes: list[tuple[float, float, float, float]],
                   rng: random.Random, strength: float = 1.0,
                   mild: bool = False) -> tuple[Image.Image, int]:
    """在标注框内对烟头做异色改色（框外不动），返回 (新图, 改色框数)。

    strength=1.0 训练用随机改色；用于 val_color 时用固定偏移。
    """
    if not boxes:
        return pil, 0
    rgb = np.asarray(pil.convert("RGB"), dtype=np.uint8).copy()
    h, w = rgb.shape[:2]
    mask = np.zeros((h, w), np.float32)
    recolored = np.zeros_like(rgb)
    touched = 0
    for cx, cy, bw, bh in boxes:
        x0 = int(round((cx - bw / 2) * w)); x1 = int(round((cx + bw / 2) * w))
        y0 = int(round((cy - bh / 2) * h)); y1 = int(round((cy + bh / 2) * h))
        pad_x = max(2, int(round((x1 - x0) * 0.12))); pad_y = max(2, int(round((y1 - y0) * 0.12)))
        X0, X1 = max(0, x0 - pad_x), min(w, x1 + pad_x)
        Y0, Y1 = max(0, y0 - pad_y), min(h, y1 + pad_y)
        if X1 - X0 < 3 or Y1 - Y0 < 3:
            continue
        crop = rgb[Y0:Y1, X0:X1]
        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV).astype(np.float32)
        if mild:
            # 温和异色改色：保留烟头纹理与真实光照，仅做中小幅度偏色
            dh = rng.choice([rng.uniform(22, 65), -rng.uniform(22, 65)])
            hsv[..., 0] = (hsv[..., 0] + dh) % 180.0
            hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(1.1, 1.45) + rng.uniform(0, 12), 0, 255)
            hsv[..., 2] = np.clip(hsv[..., 2] * rng.uniform(0.9, 1.1), 0, 255)
        elif strength >= 1.0:
            # 强色相偏移（模拟蓝 / 绿 / 紫 / 黄等与常规橙色滤嘴/白纸不同的烟头）
            dh = rng.choice([rng.uniform(45, 110), -rng.uniform(45, 110), rng.uniform(110, 150), -rng.uniform(110, 150)])
            hsv[..., 0] = (hsv[..., 0] + dh) % 180.0
            hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(1.25, 1.9) + rng.uniform(10, 35), 0, 255)
            hsv[..., 2] = np.clip(hsv[..., 2] * rng.uniform(0.75, 1.18), 0, 255)
        else:
            # 温和固定偏移（val_color 用）：整体偏色约 60~70°，保留形状纹理
            hsv[..., 0] = (hsv[..., 0] + 58.0) % 180.0
            hsv[..., 1] = np.clip(hsv[..., 1] * 1.45 + 15, 0, 255)
            hsv[..., 2] = np.clip(hsv[..., 2] * 0.92, 0, 255)
        new_crop = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        recolored[Y0:Y1, X0:X1] = new_crop
        m = np.zeros((Y1 - Y0 + 2, X1 - X0 + 2), np.float32)
        m[1:-1, 1:-1] = 1.0
        m = cv2.GaussianBlur(m, (0, 0), sigmaX=2.2)[1:-1, 1:-1]
        mask[Y0:Y1, X0:X1] = np.maximum(mask[Y0:Y1, X0:X1], m)
        touched += 1
    if touched == 0:
        return pil, 0
    m3 = mask[..., None]
    out = (rgb.astype(np.float32) * (1 - m3) + recolored.astype(np.float32) * m3).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGB"), touched


def _add_noise(pil: Image.Image, rng: random.Random, sigma: float) -> Image.Image:
    arr = np.asarray(pil.convert("RGB"), dtype=np.float32)
    noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0.0, sigma, arr.shape).astype(np.float32)
    return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8), "RGB")


def augment_one(pil: Image.Image, boxes, rng: random.Random,
                mild: bool = False) -> tuple[Image.Image, dict]:
    """单张训练图的数据增强（颜色 / 画质维度），返回 (增强图, 命中的增强项)。

    mild=True 为温和配方：色相/饱和度/亮度扰动幅度约为强配方的 1/3，去掉反相与灰度，
    避免模型过拟合合成色偏而损失真实场景泛化。
    """
    stats: dict[str, int] = {}
    img = pil.convert("RGB")

    # 1) 全局色相 / 饱和度 / 亮度 / 对比度
    dh = 0.0
    r = rng.random()
    if mild:
        if r < 0.80:
            dh = rng.uniform(-0.06, 0.06) if rng.random() < 0.90 else rng.uniform(0.08, 0.12) * rng.choice([-1, 1])
            stats["hue"] = 1
        smul = rng.uniform(0.78, 1.32) if rng.random() < 0.75 else 1.0
        vmul = rng.uniform(0.84, 1.18) if rng.random() < 0.75 else 1.0
        if smul != 1.0:
            stats["saturation"] = 1
        if vmul != 1.0:
            stats["brightness"] = 1
        if dh or smul != 1.0 or vmul != 1.0:
            img = _hsv_shift(img, dh, smul, vmul)
        if rng.random() < 0.50:
            img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.85, 1.20))
            stats["contrast"] = 1
    else:
        if r < 0.85:
            dh = rng.uniform(-0.20, 0.20) if rng.random() < 0.85 else rng.uniform(0.25, 0.5)
            stats["hue"] = 1
        smul = rng.uniform(0.35, 1.9) if rng.random() < 0.8 else 1.0
        vmul = rng.uniform(0.55, 1.45) if rng.random() < 0.8 else 1.0
        if smul != 1.0:
            stats["saturation"] = 1
        if vmul != 1.0:
            stats["brightness"] = 1
        if dh or smul != 1.0 or vmul != 1.0:
            img = _hsv_shift(img, dh, smul, vmul)
        if rng.random() < 0.65:
            img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.6, 1.45))
            stats["contrast"] = 1

    # 2) 锐化 / 模糊（画质增强）
    q = rng.random()
    if mild:
        if q < 0.35:
            img = ImageEnhance.Sharpness(img).enhance(rng.uniform(1.2, 2.0))
            stats["sharpen"] = 1
        elif q < 0.50:
            img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.25, 0.6)))
            stats["blur"] = 1
    else:
        if q < 0.50:
            factor = rng.uniform(1.5, 3.0)
            img = ImageEnhance.Sharpness(img).enhance(factor)
            stats["sharpen"] = 1
        elif q < 0.78:
            img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.1)))
            stats["blur"] = 1

    # 3) 目标框内异色改色（核心：不同颜色烟头）
    if boxes and rng.random() < (0.45 if mild else 0.80):
        img, touched = _recolor_boxes(img, boxes, rng, strength=1.0, mild=mild)
        if touched:
            stats["recolor"] = 1

    # 4) 灰度 / 反相 / 噪声 / JPEG 压缩（温和模式去掉灰度与反相）
    if mild:
        if rng.random() < 0.15:
            img = _add_noise(img, rng, rng.uniform(2.0, 7.0))
            stats["noise"] = 1
        if rng.random() < 0.20:
            stats["jpeg"] = rng.randint(70, 92)
    else:
        if rng.random() < 0.12:
            img = img.convert("L").convert("RGB")
            stats["gray"] = 1
        if rng.random() < 0.04:
            arr = 255 - np.asarray(img.convert("RGB"), dtype=np.uint8)
            img = Image.fromarray(arr, "RGB")
            stats["invert"] = 1
        if rng.random() < 0.35:
            img = _add_noise(img, rng, rng.uniform(4.0, 14.0))
            stats["noise"] = 1
        if rng.random() < 0.30:
            quality = rng.randint(45, 88)
            stats["jpeg"] = quality
    return img, stats


def make_val_color(pil: Image.Image, boxes, mild: bool = False) -> Image.Image:
    """验证集用的确定性“异色”版本：整体色相偏移 + 目标框内改色。"""
    rng = random.Random(20261225)
    if mild:
        img = _hsv_shift(pil, dh=0.12, smul=1.12, vmul=0.97)
        img = ImageEnhance.Contrast(img).enhance(1.04)
        if boxes:
            img, _ = _recolor_boxes(img, boxes, rng, strength=0.0, mild=True)
    else:
        img = _hsv_shift(pil, dh=0.30, smul=1.25, vmul=0.92)
        img = ImageEnhance.Contrast(img).enhance(1.08)
        if boxes:
            img, _ = _recolor_boxes(img, boxes, rng, strength=0.0)
    return img


def main() -> int:
    ap = argparse.ArgumentParser(description="原始数据离线颜色/画质增强（异色烟头鲁棒性）")
    ap.add_argument("--copies", type=int, default=1, help="每张原始 train 图生成的增强副本数")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default=str(OUT_DIR))
    ap.add_argument("--mild", action="store_true", help="温和增强配方（色相/饱和度扰动减半，去掉灰度与反相）")
    ap.add_argument("--include-external", action="store_true",
                    help="训练集混入 dataset_external 外部真实数据（保留真实场景泛化）")
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    out_imgs = out_dir / "images" / "train_aug"
    out_lbls = out_dir / "labels" / "train_aug"
    val_dir_name = "val_color_mild" if args.mild else "val_color"
    val_imgs = out_dir / "images" / val_dir_name
    val_lbls = out_dir / "labels" / val_dir_name
    for d in (out_imgs, out_lbls, val_imgs, val_lbls):
        d.mkdir(parents=True, exist_ok=True)

    train_files = sorted(p for p in SRC_IMAGES.iterdir() if p.is_file())
    if not train_files:
        print(f"[错误] 找不到训练图片: {SRC_IMAGES}")
        return 1
    stats = {"images": len(train_files), "copies": args.copies, "mild": args.mild,
             "include_external": args.include_external, "augmented": 0, "features": {}, "val_color": 0}
    train_list: list[str] = [str(p.resolve()) for p in train_files]
    if args.include_external:
        ext_txt = PROJECT_ROOT / "dataset" / "finetune_train.txt"
        if ext_txt.exists():
            ext_lines = [ln.strip() for ln in ext_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
            ext_real = [ln for ln in ext_lines if "dataset_external/" in ln.replace("\\", "/")]
            train_list.extend(ext_real)
            stats["external_train"] = len(ext_real)
        else:
            print("[警告] 找不到 dataset/finetune_train.txt，未混入外部真实数据")

    for idx, img_path in enumerate(train_files):
        rng = random.Random(args.seed * 100003 + idx)
        lbl_src = SRC_LABELS / f"{img_path.stem}.txt"
        boxes = _read_boxes(lbl_src)
        with Image.open(img_path) as im:
            base = im.convert("RGB")
        for c in range(max(1, args.copies)):
            aug, st = augment_one(base, boxes, rng, mild=args.mild)
            name = f"{img_path.stem}.jpg" if args.copies == 1 else f"{img_path.stem}_aug{c}.jpg"
            aug_path = out_imgs / name
            aug.save(aug_path, format="JPEG", quality=92)
            if lbl_src.exists():
                shutil.copy2(lbl_src, out_lbls / f"{aug_path.stem}.txt")
            train_list.append(str(aug_path.resolve()))
            stats["augmented"] += 1
            for k, v in st.items():
                if k == "jpeg":
                    stats["features"]["jpeg_compress"] = stats["features"].get("jpeg_compress", 0) + 1
                else:
                    stats["features"][k] = stats["features"].get(k, 0) + 1
        if (idx + 1) % 500 == 0:
            print(f"  train aug {idx + 1}/{len(train_files)}")

    # 异色验证集
    val_files = sorted(p for p in VAL_IMAGES.iterdir() if p.is_file())
    for img_path in val_files:
        lbl_src = VAL_LABELS / f"{img_path.stem}.txt"
        boxes = _read_boxes(lbl_src)
        with Image.open(img_path) as im:
            base = im.convert("RGB")
        img = make_val_color(base, boxes, mild=args.mild)
        img.save(val_imgs / f"{img_path.stem}.jpg", format="JPEG", quality=92)
        if lbl_src.exists():
            shutil.copy2(lbl_src, val_lbls / f"{img_path.stem}.txt")
        stats["val_color"] += 1
    print(f"  {val_dir_name} {len(val_files)}")

    suffix = "_mild" if args.mild else ""
    list_txt = out_dir / f"train_aug{suffix}.txt"
    list_txt.write_text("\n".join(train_list) + "\n", encoding="utf-8")
    yaml_path = out_dir / f"aug{suffix}.yaml"
    val_color_rel = f"{val_imgs.relative_to(PROJECT_ROOT).as_posix()}"
    yaml_path.write_text(
        "# 温和增强微调配置：原始 2000 + 温和颜色增强 2000 + 外部真实数据（同标签）；val 保持原始 val\n"
        f"path: {PROJECT_ROOT.as_posix()}\n"
        f"train: {list_txt.relative_to(PROJECT_ROOT).as_posix()}\n"
        "val: dataset/images/val\n"
        "nc: 1\n"
        "names:\n"
        "  0: cig_butt\n"
        f"# 异色验证集: {val_color_rel}\n",
        encoding="utf-8",
    )
    if args.mild:
        val_yaml = out_dir / "val_color_mild.yaml"
        val_yaml.write_text(
            "# 温和异色验证集：原始 val 200 张做中小幅度色相偏移 + 框内改色（标签同 dataset/labels/val）\n"
            f"path: {PROJECT_ROOT.as_posix()}\n"
            "train: dataset/images/train\n"
            f"val: {val_color_rel}\n"
            "nc: 1\n"
            "names:\n"
            "  0: cig_butt\n",
            encoding="utf-8",
        )
        stats["val_color_yaml"] = str(val_yaml)
    stats["train_total"] = len(train_list)
    stats["list_file"] = str(list_txt)
    stats["yaml"] = str(yaml_path)
    stats["val_color_dir"] = str(val_imgs)
    (out_dir / f"summary{suffix}.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
