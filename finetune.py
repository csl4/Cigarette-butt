# -*- coding: utf-8 -*-
"""在原始数据集基础上，加入网络公开真实数据做微调（不强依赖原始 yolo26n.pt 预训练权重）。

微调数据：dataset/finetune.yaml
    train = 原始 dataset/images/train（2000 张） + dataset_external 外部真实数据（TACO / Kaggle）
    val   = 原始 dataset/images/val（200 张，保持不变，便于和微调前指标直接对比）

默认配方（v2，针对外部真实场景 mAP@0.5:0.95 优化）：
    40 轮、lr0=0.0005、patience=10、close_mosaic=8、degrees=12、scale=0.6、
    multi_scale=0.3、mixup=0.05，并且 save_period=1 逐轮保存 epochN.pt，
    训练结束后用 select_finetune_weight.py 在「外部 val + 原始 val」上联合挑选权重。

用法：
    python finetune.py                      # 默认 40 轮、imgsz=640、从 models/best.pt 微调
    python finetune.py --epochs 24 --workers 0
    python finetune.py --name cig_butt_yolo26n_ft_v2 --export models/best_finetune_v2_raw.pt
输出：
    runs/finetune/cig_butt_yolo26n_ft/       训练曲线、验证结果、weights/{best,last,epochN}.pt
    models/best_finetune.pt                  复制出的最佳权重（不覆盖 models/best.pt）
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from config import MODEL_PATH, PROJECT_ROOT, YOLO26_REPO


def main() -> int:
    parser = argparse.ArgumentParser(description="YOLO26 烟头检测模型微调（原始数据 + 外部真实数据）")
    parser.add_argument("--data", type=str, default=str(PROJECT_ROOT / "dataset" / "finetune.yaml"))
    parser.add_argument("--weights", type=str, default=str(MODEL_PATH), help="微调起点权重，默认 models/best.pt")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr0", type=float, default=0.0005, help="初始学习率（微调用小学习率）")
    parser.add_argument("--lrf", type=float, default=0.01, help="最终学习率 = lr0 * lrf")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--freeze", type=int, default=0, help="冻结前 N 层（0 表示不冻结）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--close-mosaic", type=int, default=8, dest="close_mosaic",
                        help="最后 N 轮关闭 mosaic（给模型收尾的干净样本）")
    parser.add_argument("--degrees", type=float, default=12.0, help="随机旋转角度（±）")
    parser.add_argument("--scale", type=float, default=0.6, help="随机缩放比例（±）")
    parser.add_argument("--mixup", type=float, default=0.05, help="mixup 概率")
    parser.add_argument("--multi-scale", type=float, default=0.3, dest="multi_scale",
                        help="多尺度训练幅度（0 表示关闭），提升不同分辨率下的鲁棒性")
    parser.add_argument("--save-period", type=int, default=1, dest="save_period",
                        help="每 N 轮另存一份 epochN.pt（用于联合挑选权重），<=0 关闭")
    parser.add_argument("--cache", action="store_true", help="缓存图片到内存（内存紧张时不要开）")
    parser.add_argument("--name", type=str, default="cig_butt_yolo26n_ft")
    parser.add_argument("--export", type=str, default=str(PROJECT_ROOT / "models" / "best_finetune.pt"))
    args = parser.parse_args()

    if YOLO26_REPO.exists():
        sys.path.insert(0, str(YOLO26_REPO))
    import ultralytics
    from ultralytics import YOLO

    print(f"[环境] ultralytics {ultralytics.__version__} <- {Path(ultralytics.__file__).parent}")
    print(f"[数据] {args.data}")
    print(f"[起点权重] {args.weights}")
    if not Path(args.data).exists():
        raise FileNotFoundError(f"找不到微调数据配置: {args.data}，请先运行 prepare_finetune_data.py")
    if not Path(args.weights).exists():
        raise FileNotFoundError(f"找不到权重: {args.weights}")

    project_dir = PROJECT_ROOT / "runs" / "finetune"
    project_dir.mkdir(parents=True, exist_ok=True)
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
        optimizer="AdamW",
        lr0=args.lr0,
        lrf=args.lrf,
        cos_lr=True,
        warmup_epochs=1.0,
        freeze=args.freeze if args.freeze > 0 else None,
        patience=args.patience,
        seed=args.seed,
        deterministic=True,
        close_mosaic=args.close_mosaic,
        degrees=args.degrees,
        scale=args.scale,
        mixup=args.mixup,
        multi_scale=args.multi_scale,
        save_period=args.save_period,
        cache=args.cache,
        amp=True,
        plots=True,
        val=True,
        save=True,
        verbose=True,
    )
    ckpt_dir = Path(model.trainer.save_dir) / "weights"
    best = ckpt_dir / "best.pt"
    if best.exists():
        out = Path(args.export)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, out)
        print(f"[导出] 微调最佳权重: {out} ({out.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"[输出] 训练目录: {project_dir / args.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
