# -*- coding: utf-8 -*-
"""对 real_test 真实场景图做定性推理，生成总览图与 JSON 明细。

用法：
    python predict_demo.py
输出：
    docs/images/real_test_predictions.jpg   5x2 真实场景预测总览（WebUI 模型页展示）
    docs/predictions/*.jpg                  单张带框结果
    outputs/real_test_results.json          全部图片的结构化结果
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from config import DEFAULT_CONF, DEFAULT_IOU, OUTPUT_DIR, PROJECT_ROOT
from detector import annotate_image, get_detector, load_image

TEST_DIR = PROJECT_ROOT / "dataset" / "images" / "test"


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\arialbd.ttf"):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


def build_grid(items: list[dict], out_path: Path, cols: int = 5, cell: int = 320) -> None:
    rows = (len(items) + cols - 1) // cols
    label_h, title_h, pad = 38, 58, 12
    width = cols * cell
    height = title_h + rows * (cell + label_h)
    canvas = Image.new("RGB", (width, height), (18, 25, 35))
    draw = ImageDraw.Draw(canvas)
    title_font, label_font = _font(24), _font(16)
    draw.text((18, 14), "real_test 真实场景定性测试", font=title_font, fill=(255, 255, 255))
    right_text = "YOLO26n  ·  imgsz=512  ·  conf=0.25"
    tb = draw.textbbox((0, 0), right_text, font=_font(15))
    draw.text((width - (tb[2] - tb[0]) - 18, 20), right_text, font=_font(15), fill=(170, 184, 200))

    for i, item in enumerate(items):
        r, c = divmod(i, cols)
        x = c * cell
        y = title_h + r * (cell + label_h)
        im = Image.open(item["annotated_path"]).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y))
        # 标签栏
        draw.rectangle([x, y + cell, x + cell - 1, y + cell + label_h - 1], fill=(27, 37, 50))
        draw.text((x + 8, y + cell + 8), item["filename"], font=label_font, fill=(232, 238, 245))
        count = item["result"]["count"]
        conf = item["result"]["max_confidence"]
        badge = f"{count} 个 · {conf * 100:.1f}%" if count else "未检出"
        color = (255, 112, 100) if count else (80, 200, 150)
        tb = draw.textbbox((0, 0), badge, font=label_font)
        draw.text((x + cell - (tb[2] - tb[0]) - 10, y + cell + 8), badge, font=label_font, fill=color)
        # 细分割线
        draw.line([x, y + cell, x + cell, y + cell], fill=(45, 58, 75), width=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=92)
    print(f"[输出] 真实场景总览图: {out_path}")


def main() -> None:
    detector = get_detector()
    files = sorted(p for p in TEST_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    if not files:
        raise FileNotFoundError(f"找不到 real_test 图片: {TEST_DIR}")

    pred_dir = PROJECT_ROOT / "docs" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    items: list[dict] = []
    print(f"[推理] real_test 共 {len(files)} 张，conf={DEFAULT_CONF}, iou={DEFAULT_IOU}")
    for path in files:
        pil = load_image(path)
        result = detector.detect(pil, conf=DEFAULT_CONF, iou=DEFAULT_IOU, filename=path.name)
        annotated = annotate_image(pil, result["detections"])
        out_img = pred_dir / f"{path.stem}_pred.jpg"
        annotated.save(out_img, format="JPEG", quality=92)
        items.append({"filename": path.name, "annotated_path": str(out_img), "result": result})
        print(
            f"  {path.name}: 检测到 {result['count']} 个烟头, 最高置信度 {result['max_confidence']:.4f}, "
            f"推理 {result['inference_ms']:.1f} ms"
        )

    build_grid(items, PROJECT_ROOT / "docs" / "images" / "real_test_predictions.jpg")
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "real_test 无公开标注，以下仅作定性结果展示，不计算 mAP",
        "thresholds": {"conf": DEFAULT_CONF, "iou": DEFAULT_IOU, "imgsz": detector.imgsz},
        "total_images": len(items),
        "images_with_detection": sum(1 for it in items if it["result"]["count"] > 0),
        "total_detections": sum(it["result"]["count"] for it in items),
        "results": items,
    }
    report_file = OUTPUT_DIR / "real_test_results.json"
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[输出] 明细 JSON: {report_file}")
    print(
        f"[汇总] real_test {len(items)} 张，检出烟头的图片 {report['images_with_detection']} 张，"
        f"共检出 {report['total_detections']} 个烟头"
    )


if __name__ == "__main__":
    main()
