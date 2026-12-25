# -*- coding: utf-8 -*-
"""烟头检测核心引擎：模型加载、推理、结果结构化与检测框绘制。

Flask JSON API 与 Gradio WebUI 共用本模块，保证两端推理参数与返回格式一致。
"""
from __future__ import annotations

import base64
import io
import json
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

from config import (
    BOX_COLOR_HEX,
    CLASS_NAMES,
    CLASS_NAMES_CN,
    DEFAULT_CONF,
    DEFAULT_DEVICE,
    DEFAULT_IMGSZ,
    DEFAULT_IOU,
    MODEL_INFO_FILE,
    MODEL_NAME,
    MODEL_PATH,
    OUTPUT_DIR,
)

# 允许的图片格式
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class DetectorError(RuntimeError):
    """检测器基础异常。"""


class ModelNotReadyError(DetectorError):
    """模型权重不存在或加载失败。"""


class InvalidImageError(DetectorError):
    """上传内容不是可解析的图片。"""


class InvalidParameterError(DetectorError):
    """推理参数不合法。"""


def _resolve_device(device: str | None) -> str:
    """把 auto 解析为实际可用设备。"""
    device = (device or "auto").strip()
    if device.lower() == "auto":
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:  # pragma: no cover
            return "cpu"
    if device.lower().startswith("cuda"):
        try:
            import torch

            if not torch.cuda.is_available():
                return "cpu"
        except Exception:  # pragma: no cover
            return "cpu"
    return device


def _get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font_path in (
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(font_path).exists():
            try:
                return ImageFont.truetype(font_path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def validate_thresholds(conf: Any = DEFAULT_CONF, iou: Any = DEFAULT_IOU) -> tuple[float, float]:
    """校验置信度与 IoU 阈值，返回 float。"""
    try:
        conf_f = float(conf)
        iou_f = float(iou)
    except (TypeError, ValueError) as exc:
        raise InvalidParameterError("conf 与 iou 必须是 0~1 之间的数字") from exc
    if not (0.0 < conf_f <= 1.0):
        raise InvalidParameterError("conf 必须满足 0 < conf <= 1")
    if not (0.0 < iou_f <= 1.0):
        raise InvalidParameterError("iou 必须满足 0 < iou <= 1")
    return conf_f, iou_f


def load_image(source: Any) -> Image.Image:
    """把 PIL / bytes / 本地路径读为 RGB 图像，并按 EXIF 自动旋转。"""
    try:
        if isinstance(source, Image.Image):
            img = ImageOps.exif_transpose(source)
            if img.mode != "RGB":
                img = img.convert("RGB")
            return img.copy()
        if isinstance(source, (bytes, bytearray, memoryview)):
            img = Image.open(io.BytesIO(bytes(source)))
            img = ImageOps.exif_transpose(img)
            return img.convert("RGB")
        if isinstance(source, (str, Path)):
            with Image.open(source) as im:
                img = ImageOps.exif_transpose(im)
                return img.convert("RGB")
        raise InvalidImageError("不支持的图片输入类型")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError("无法解析图片，请确认上传的是有效的 JPG/PNG/BMP/WEBP 文件") from exc


def decode_base64_image(value: str) -> Image.Image:
    """解析纯 base64 或 data URL 形式的图片。"""
    if not isinstance(value, str) or not value.strip():
        raise InvalidImageError("image 字段不能为空")
    raw = value.strip()
    if raw.startswith("data:"):
        if "," not in raw:
            raise InvalidImageError("base64 data URL 格式不正确")
        raw = raw.split(",", 1)[1]
    try:
        data = base64.b64decode(raw, validate=False)
    except Exception as exc:
        raise InvalidImageError("base64 解码失败") from exc
    return load_image(data)


def encode_image_base64(image: Image.Image, fmt: str = "JPEG", quality: int = 90) -> str:
    """PIL 图像编码为 data URL，方便 JSON 直接返回带框图片。"""
    buffer = io.BytesIO()
    if fmt.upper() == "JPEG":
        image.convert("RGB").save(buffer, format="JPEG", quality=quality, optimize=True)
        mime = "image/jpeg"
    else:
        image.save(buffer, format="PNG", optimize=True)
        mime = "image/png"
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def annotate_image(image: Image.Image, detections: list[dict], show_conf: bool = True) -> Image.Image:
    """在图片上绘制检测框、中文类别标签与置信度。"""
    base = image.convert("RGB")
    w, h = base.size
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    font_size = max(16, min(30, int(min(w, h) * 0.034)))
    font = _get_font(font_size)
    red = (230, 46, 46, 255)
    red_fill = (230, 46, 46, 36)
    white = (255, 255, 255, 235)

    for det in detections:
        x1, y1, x2, y2 = det["bbox_xyxy"]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)
        # 半透明填充 + 白色外描边 + 红色主线，浅色/深色背景都清晰
        odraw.rectangle([x1, y1, x2, y2], fill=red_fill)
        odraw.rectangle([x1 - 2, y1 - 2, x2 + 2, y2 + 2], outline=white, width=2)
        odraw.rectangle([x1, y1, x2, y2], outline=red, width=3)

        label = f"烟头 {det['confidence']:.2f}" if show_conf else "烟头"
        tb = odraw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad_x, pad_y = 8, 5
        bw, bh = tw + pad_x * 2, th + pad_y * 2 + 2
        lx = int(min(max(4, x1), max(4, w - bw - 4)))
        if y1 - bh - 4 >= 0:
            ly = int(y1 - bh - 4)
        elif y2 + bh + 4 <= h:
            ly = int(y2 + 4)
        else:
            ly = int(max(4, y1 + 4))
        odraw.rounded_rectangle([lx, ly, lx + bw, ly + bh], radius=6, fill=red)
        odraw.text((lx + pad_x, ly + pad_y - 2), label, font=font, fill=(255, 255, 255, 255))

    out = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(out)
    # 左上角检测汇总角标
    count = len(detections)
    badge = f"检测到 {count} 个烟头" if count else "未检测到烟头"
    bfont = _get_font(max(15, int(font_size * 0.86)))
    tb = draw.textbbox((0, 0), badge, font=bfont)
    bw, bh = tb[2] - tb[0] + 26, tb[3] - tb[1] + 16
    bg = (230, 46, 46) if count else (34, 139, 87)
    draw.rounded_rectangle([12, 12, 12 + bw, 12 + bh], radius=8, fill=bg)
    draw.text((25, 18), badge, font=bfont, fill=(255, 255, 255))
    return out


class CigaretteButtDetector:
    """线程安全的单例式烟头检测器（Flask 多线程共用一把推理锁）。"""

    def __init__(self, weights: str | Path | None = None, device: str | None = None,
                 imgsz: int = DEFAULT_IMGSZ) -> None:
        self.weights = Path(weights or MODEL_PATH)
        if not self.weights.exists():
            raise ModelNotReadyError(f"模型权重不存在: {self.weights}")
        try:
            from ultralytics import YOLO

            self.model = YOLO(str(self.weights))
        except Exception as exc:
            raise ModelNotReadyError(f"模型加载失败: {exc}") from exc
        self.device = _resolve_device(device or DEFAULT_DEVICE)
        self.imgsz = int(imgsz)
        self.model_name = MODEL_NAME
        self._lock = threading.Lock()
        self.loaded_at = time.strftime("%Y-%m-%d %H:%M:%S")
        self._warmup()

    def _warmup(self) -> None:
        """启动时做一次推理，避免首个请求因 CUDA/算子初始化而过慢。"""
        try:
            dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
            with self._lock:
                self.model.predict(
                    source=dummy, imgsz=self.imgsz, conf=0.99, device=self.device,
                    verbose=False, save=False,
                )
        except Exception:
            # 预热失败不影响后续请求（例如 CPU 环境首次较慢）
            pass

    @property
    def names(self) -> dict[int, str]:
        return {int(k): str(v) for k, v in self.model.names.items()}

    def detect(self, image: Any, conf: Any = DEFAULT_CONF, iou: Any = DEFAULT_IOU,
               imgsz: int | None = None, filename: str | None = None) -> dict[str, Any]:
        """对单张图片执行检测，返回可直接 JSON 序列化的标准结构。"""
        conf_f, iou_f = validate_thresholds(conf, iou)
        img = load_image(image)
        width, height = img.size
        if width < 2 or height < 2:
            raise InvalidImageError("图片尺寸过小，无法检测")
        model_imgsz = int(imgsz) if imgsz else self.imgsz
        if model_imgsz not in (320, 416, 512, 640, 800, 960, 1280):
            model_imgsz = self.imgsz

        start = time.perf_counter()
        with self._lock:
            results = self.model.predict(
                source=img,
                conf=conf_f,
                iou=iou_f,
                imgsz=model_imgsz,
                device=self.device,
                max_det=100,
                verbose=False,
                save=False,
            )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        result = results[0]
        names = self.names

        detections: list[dict[str, Any]] = []
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy_arr = boxes.xyxy.detach().cpu().numpy()
            conf_arr = boxes.conf.detach().cpu().numpy()
            cls_arr = boxes.cls.detach().cpu().numpy().astype(int)
            order = np.argsort(-conf_arr)
            for rank, idx in enumerate(order, start=1):
                x1, y1, x2, y2 = [float(v) for v in xyxy_arr[idx]]
                x1, y1 = max(0.0, min(x1, width)), max(0.0, min(y1, height))
                x2, y2 = max(0.0, min(x2, width)), max(0.0, min(y2, height))
                bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
                cls_id = int(cls_arr[idx])
                cls_name = names.get(cls_id, f"class_{cls_id}")
                detections.append(
                    {
                        "id": rank,
                        "class_id": cls_id,
                        "class_name": cls_name,
                        "class_name_cn": CLASS_NAMES_CN.get(cls_id, cls_name),
                        "confidence": round(float(conf_arr[idx]), 4),
                        "bbox_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                        "bbox_xywh_norm": [
                            round((x1 + x2) / 2 / width, 6),
                            round((y1 + y2) / 2 / height, 6),
                            round(bw / width, 6),
                            round(bh / height, 6),
                        ],
                        "bbox_wh_px": [round(bw, 1), round(bh, 1)],
                        "area_ratio": round((bw * bh) / (width * height), 6),
                    }
                )

        speed = {}
        raw_speed = getattr(result, "speed", None) or {}
        for key in ("preprocess", "inference", "postprocess"):
            if key in raw_speed:
                speed[key] = round(float(raw_speed[key]), 2)

        count = len(detections)
        class_counts = dict(Counter(d["class_name"] for d in detections))
        return {
            "success": True,
            "filename": filename or "image",
            "image_size": {"width": width, "height": height},
            "model": {
                "name": self.model_name,
                "weights": self.weights.name,
                "device": self.device,
                "imgsz": model_imgsz,
            },
            "thresholds": {"conf": conf_f, "iou": iou_f},
            "detected": count > 0,
            "alert": "发现烟头，请及时清理并核查吸烟行为" if count else "画面中未发现烟头",
            "count": count,
            "class_counts": class_counts,
            "max_confidence": max((d["confidence"] for d in detections), default=0.0),
            "inference_ms": round(elapsed_ms, 2),
            "speed_ms": speed,
            "detections": detections,
        }

    def detect_and_annotate(self, image: Any, conf: Any = DEFAULT_CONF, iou: Any = DEFAULT_IOU,
                            imgsz: int | None = None, filename: str | None = None
                            ) -> tuple[Image.Image, dict[str, Any]]:
        """检测并返回（带框 PIL 图片, 结构化结果）。"""
        img = load_image(image)
        result = self.detect(img, conf=conf, iou=iou, imgsz=imgsz, filename=filename)
        return annotate_image(img, result["detections"]), result


# ---------------------------------------------------------------------------
# 全局单例
# ---------------------------------------------------------------------------
_detector: CigaretteButtDetector | None = None
_detector_lock = threading.Lock()


def get_detector() -> CigaretteButtDetector:
    """延迟加载全局检测器，供 Flask 与 Gradio 共用。"""
    global _detector
    if _detector is None:
        with _detector_lock:
            if _detector is None:
                _detector = CigaretteButtDetector()
    return _detector


def get_model_info() -> dict[str, Any]:
    """读取评估脚本生成的模型信息，附带当前运行环境。"""
    info: dict[str, Any] = {
        "model_name": MODEL_NAME,
        "classes": {str(k): v for k, v in CLASS_NAMES.items()},
        "classes_cn": {str(k): v for k, v in CLASS_NAMES_CN.items()},
    }
    if MODEL_INFO_FILE.exists():
        try:
            info.update(json.loads(MODEL_INFO_FILE.read_text(encoding="utf-8")))
        except Exception:
            pass
    info["weights_exists"] = MODEL_PATH.exists()
    info["weights_size_mb"] = round(MODEL_PATH.stat().st_size / 1024 / 1024, 2) if MODEL_PATH.exists() else 0
    if _detector is not None:
        info["runtime"] = {
            "device": _detector.device,
            "imgsz": _detector.imgsz,
            "loaded_at": _detector.loaded_at,
        }
    return info
