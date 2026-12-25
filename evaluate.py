# -*- coding: utf-8 -*-
"""在验证集上评估最佳权重，生成指标文件与可视化图。

用法：
    python evaluate.py
    python evaluate.py --weights models/best_finetune.pt --name cig_butt_yolo26n_ft \
        --train-dir runs/finetune/cig_butt_yolo26n_ft --workers 0   # 评估微调后的部署权重
输出：
    runs/val/<name>/            官方验证输出（曲线、混淆矩阵、预测批次图）
    docs/images/*.png|jpg       复制给 WebUI / README 使用的关键图
    models/model_info.json      供 Flask /api/model 与 WebUI 指标卡读取
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from config import (
    DATA_YAML,
    MODEL_INFO_FILE,
    MODEL_PATH,
    PROJECT_ROOT,
    YOLO26_REPO,
)

if YOLO26_REPO.exists():
    sys.path.insert(0, str(YOLO26_REPO))

import ultralytics  # noqa: E402
from ultralytics import YOLO  # noqa: E402


def _f(v) -> float:
    """把 numpy / tensor 标量安全转为 float。"""
    try:
        return float(v)
    except Exception:
        return 0.0


def _copy_if_exists(src: Path, dst: Path) -> bool:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="验证集评估：写 model_info.json 并复制可视化图")
    parser.add_argument("--weights", type=str, default=str(MODEL_PATH), help="待评估权重（默认 models/best.pt）")
    parser.add_argument("--imgsz", type=int, default=512, help="验证输入尺寸（默认与原训练一致 512）")
    parser.add_argument("--name", type=str, default="cig_butt_yolo26n", help="runs/val/<name> 输出目录名")
    parser.add_argument("--train-dir", type=str, default=str(PROJECT_ROOT / "runs" / "train" / "cig_butt_yolo26n"),
                        help="对应训练目录（读 args.yaml / results.csv / results.png）")
    parser.add_argument("--out", type=str, default=str(MODEL_INFO_FILE), help="指标 JSON 输出路径")
    parser.add_argument("--workers", type=int, default=2, help="DataLoader 进程数（Windows 内存紧张时用 0）")
    args = parser.parse_args()

    weights = Path(args.weights)
    info_file = Path(args.out)
    train_dir = Path(args.train_dir)
    if not weights.exists():
        raise FileNotFoundError(f"找不到模型权重: {weights}，请先运行 train.py")
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"找不到数据配置: {DATA_YAML}，请先运行 prepare_dataset.py")

    print(f"[评估] 权重: {weights}")
    print(f"[评估] 数据: {DATA_YAML}")
    model = YOLO(str(weights))
    start = time.time()
    metrics = model.val(
        data=str(DATA_YAML),
        split="val",
        imgsz=args.imgsz,
        batch=8,
        device="0",
        workers=args.workers,
        project=str(PROJECT_ROOT / "runs" / "val"),
        name=args.name,
        exist_ok=True,
        plots=True,
        save_json=False,
        verbose=True,
    )
    elapsed = time.time() - start

    box = metrics.box
    names = {int(k): str(v) for k, v in model.names.items()}
    per_class: dict[str, dict] = {}
    ap_classes = list(getattr(box, "ap_class_index", range(len(box.p))))
    for j, cls_idx in enumerate(ap_classes):
        name = names.get(int(cls_idx), str(cls_idx))
        per_class[name] = {
            "precision": round(_f(box.p[j]), 6),
            "recall": round(_f(box.r[j]), 6),
            "f1": round(_f(box.f1[j]), 6),
            "ap50": round(_f(box.ap50[j]), 6),
            "ap50_95": round(_f(box.ap[j]), 6),
        }

    speed = {k: round(_f(v), 3) for k, v in (getattr(metrics, "speed", {}) or {}).items()}
    val_metrics = {
        "precision": round(_f(box.mp), 6),
        "recall": round(_f(box.mr), 6),
        "map50": round(_f(box.map50), 6),
        "map75": round(_f(box.map75), 6),
        "map50_95": round(_f(box.map), 6),
        "per_class": per_class,
        "speed_ms": speed,
        "fitness": round(_f(getattr(metrics, "fitness", 0.0)), 6),
    }

    # 训练配置（args.yaml 在断点续训后会记录 model=last.pt / optimizer=AdamW；微调时 data=finetune.yaml）
    train_args_file = train_dir / "args.yaml"
    train_cfg: dict = {}
    is_finetune = False
    if train_args_file.exists():
        raw = yaml.safe_load(train_args_file.read_text(encoding="utf-8")) or {}
        raw_model = Path(str(raw.get("model", "yolo26n.pt"))).name
        is_finetune = "finetune" in Path(str(raw.get("data", ""))).name.lower()
        resumed = raw_model in {"last.pt", "best.pt"}
        optimizer_raw = str(raw.get("optimizer", "auto"))
        if is_finetune:
            train_cfg = {
                "weights": "models/best.pt（微调起点：原始数据训练权重）",
                "finetune": True,
                "epochs": raw.get("epochs"),
                "imgsz": raw.get("imgsz"),
                "batch": raw.get("batch"),
                "workers": raw.get("workers"),
                "seed": raw.get("seed"),
                "patience": raw.get("patience"),
                "optimizer": f"{optimizer_raw}（auto 自动选择）" if optimizer_raw.lower() == "adamw" else optimizer_raw,
                "lr0": raw.get("lr0"),
                "lrf": raw.get("lrf"),
                "warmup_epochs": raw.get("warmup_epochs"),
                "cos_lr": raw.get("cos_lr"),
                "close_mosaic": raw.get("close_mosaic"),
                "data": Path(str(raw.get("data", ""))).name,
            }
        else:
            train_cfg = {
                "weights": "yolo26n.pt" if resumed else raw_model,
                "resumed_from": raw_model if resumed else None,
                "epochs": raw.get("epochs"),
                "imgsz": raw.get("imgsz"),
                "batch": raw.get("batch"),
                "workers": raw.get("workers"),
                "seed": raw.get("seed"),
                "patience": raw.get("patience"),
                "optimizer": f"{optimizer_raw}（auto 自动选择）" if optimizer_raw.lower() == "adamw" else optimizer_raw,
                "cos_lr": raw.get("cos_lr"),
                "close_mosaic": raw.get("close_mosaic"),
                "data": Path(str(raw.get("data", ""))).name,
            }
    # 从 results.csv 统计实际完成轮次、最佳轮次（按 fitness = 0.1*mAP50 + 0.9*mAP50-95）
    results_csv = train_dir / "results.csv"
    if results_csv.exists():
        import csv

        rows = list(csv.DictReader(results_csv.open(encoding="utf-8")))
        if rows:
            def _fit(r: dict) -> float:
                return 0.1 * _f(r.get("metrics/mAP50(B)")) + 0.9 * _f(r.get("metrics/mAP50-95(B)"))

            best_row = max(rows, key=_fit)
            train_cfg["completed_epochs"] = max(int(float(r["epoch"])) for r in rows)
            train_cfg["best_epoch"] = int(float(best_row["epoch"]))
            train_cfg["best_map50_95_by_epoch"] = round(_f(best_row.get("metrics/mAP50-95(B)")), 6)

    # 数据集统计
    dataset_cfg: dict = {"train_images": 2000, "val_images": 200, "test_images": 10, "classes": names}
    stats_file = PROJECT_ROOT / "dataset" / "statistics.json"
    if stats_file.exists():
        st = json.loads(stats_file.read_text(encoding="utf-8"))
        dataset_cfg.update(
            {
                "train_images": st.get("splits", {}).get("train", {}).get("images", 0),
                "val_images": st.get("splits", {}).get("val", {}).get("images", 0),
                "test_images": st.get("splits", {}).get("test", {}).get("images", 0),
                "train_annotations": st.get("splits", {}).get("train", {}).get("annotations", 0),
                "val_annotations": st.get("splits", {}).get("val", {}).get("annotations", 0),
                "annotation_source": "COCO -> YOLO",
            }
        )
    if is_finetune:
        # 微调后的部署权重：训练集 = 原始 train + dataset_external/train（含 TACO / Kaggle 外部真实数据）
        ext_summary = PROJECT_ROOT / "dataset_external" / "summary.json"
        if ext_summary.exists():
            ext_tr = (json.loads(ext_summary.read_text(encoding="utf-8")).get("splits", {}) or {}).get("train", {})
            base_tr = int(dataset_cfg.get("train_images", 0))
            base_ann = int(dataset_cfg.get("train_annotations", 0))
            ext_img = int(ext_tr.get("images", 0))
            ext_box = int(ext_tr.get("boxes", 0))
            dataset_cfg.update(
                {
                    "base_train_images": base_tr,
                    "external_train_images": ext_img,
                    "external_train_annotations": ext_box,
                    "train_images": base_tr + ext_img,
                    "train_annotations": base_ann + ext_box,
                    "external_sources": ext_tr.get("by_source", {}),
                    "annotation_source": "COCO -> YOLO（原始）+ 外部公开真实数据去重后 YOLO（微调）",
                }
            )

    info = {
        "model_name": "YOLO26n",
        "task": "detect",
        "framework": f"Ultralytics YOLO26 {ultralytics.__version__}",
        "code_base": str(YOLO26_REPO),
        "weights_file": weights.name,
        "weights_size_mb": round(weights.stat().st_size / 1024 / 1024, 2),
        "classes": {str(k): v for k, v in names.items()},
        "classes_cn": {"0": "烟头"},
        "val_split": "dataset/images/val（200 张，未参与训练）",
        "val_imgsz": args.imgsz,
        "val_metrics": val_metrics,
        "train_config": train_cfg,
        "dataset": dataset_cfg,
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "eval_seconds": round(elapsed, 2),
        "eval_output_dir": f"runs/val/{args.name}",
    }
    info_file.parent.mkdir(parents=True, exist_ok=True)
    info_file.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[输出] 模型信息已写入: {info_file}")

    # 复制关键图到 docs/images
    val_dir = Path(getattr(metrics, "save_dir", PROJECT_ROOT / "runs" / "val" / args.name))
    docs_img = PROJECT_ROOT / "docs" / "images"
    copy_map = [
        (val_dir / "BoxPR_curve.png", docs_img / "BoxPR_curve.png"),
        (val_dir / "BoxF1_curve.png", docs_img / "BoxF1_curve.png"),
        (val_dir / "BoxP_curve.png", docs_img / "BoxP_curve.png"),
        (val_dir / "BoxR_curve.png", docs_img / "BoxR_curve.png"),
        (val_dir / "confusion_matrix.png", docs_img / "confusion_matrix.png"),
        (val_dir / "confusion_matrix_normalized.png", docs_img / "confusion_matrix_normalized.png"),
        (val_dir / "val_batch0_pred.jpg", docs_img / "val_batch0_pred.jpg"),
        (train_dir / "results.png", docs_img / "results.png"),
    ]
    for src, dst in copy_map:
        print(f"[复制] {src.name}: {'成功' if _copy_if_exists(src, dst) else '源文件不存在'}")

    print("\n=== 验证集评估结果 ===")
    print(f"Precision : {val_metrics['precision']:.4f}")
    print(f"Recall    : {val_metrics['recall']:.4f}")
    print(f"mAP@50    : {val_metrics['map50']:.4f}")
    print(f"mAP@75    : {val_metrics['map75']:.4f}")
    print(f"mAP@50-95 : {val_metrics['map50_95']:.4f}")
    print(f"各类别    : {json.dumps(per_class, ensure_ascii=False)}")
    print(f"推理耗时  : {speed}")


if __name__ == "__main__":
    main()
