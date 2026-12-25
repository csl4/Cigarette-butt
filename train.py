# -*- coding: utf-8 -*-
"""基于现有 YOLO26 代码训练烟头检测模型。

用法：
    python train.py                      # 默认训练 50 轮，RTX 4060 约 10~20 分钟
    python train.py --epochs 2 --name smoke_test   # 冒烟测试
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from config import DATA_YAML, MODEL_PATH, PROJECT_ROOT, YOLO26_REPO


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO26 烟头检测训练")
    parser.add_argument("--data", type=str, default=str(DATA_YAML))
    parser.add_argument("--weights", type=str, default=str(YOLO26_REPO / "yolo26n.pt"),
                        help="预训练权重，默认使用原代码目录中的 yolo26n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=512, help="原图尺寸为 512x512")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", type=str, default="cig_butt_yolo26n")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    # 复用原代码目录 E:/.../04_yolo26-master 中的 ultralytics 实现
    if YOLO26_REPO.exists():
        sys.path.insert(0, str(YOLO26_REPO))
    import ultralytics
    from ultralytics import YOLO

    print(f"[环境] ultralytics {ultralytics.__version__} <- {Path(ultralytics.__file__).parent}")
    print(f"[数据] {args.data}")
    print(f"[权重] {args.weights}")

    project_dir = PROJECT_ROOT / "runs" / "train"
    project_dir.mkdir(parents=True, exist_ok=True)

    if args.resume:
        last_ckpt = project_dir / args.name / "weights" / "last.pt"
        if not last_ckpt.exists():
            raise FileNotFoundError(f"找不到可恢复训练的权重: {last_ckpt}")
        model = YOLO(str(last_ckpt))
        model.train(resume=True)
        ckpt_dir = project_dir / args.name / "weights"
    else:
        model = YOLO(args.weights)
        model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            project=str(project_dir),
            name=args.name,
            exist_ok=True,
            pretrained=True,
            optimizer="auto",
            patience=args.patience,
            seed=args.seed,
            deterministic=True,
            cos_lr=True,
            close_mosaic=10 if args.epochs >= 20 else 0,
            amp=True,
            plots=True,
            val=True,
            save=True,
            verbose=True,
        )
        ckpt_dir = Path(model.trainer.save_dir) / "weights"

    best = ckpt_dir / "best.pt"
    if best.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, MODEL_PATH)
        print(f"[导出] 最佳权重已复制到: {MODEL_PATH}")
        print(f"[导出] 最佳权重大小: {MODEL_PATH.stat().st_size / 1024 / 1024:.2f} MB")
    else:
        print(f"[警告] 未找到 best.pt: {best}")


if __name__ == "__main__":
    main()
