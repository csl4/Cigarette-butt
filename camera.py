# -*- coding: utf-8 -*-
"""摄像头 / 视频流实时烟头检测模块。

支持三类视频源（通过 config.CAMERA_DEFAULT_SOURCE 或启动参数/接口指定）：
- 本机 USB 摄像头：``0``、``1`` ...
- 网络摄像头：``rtsp://user:pass@ip:554/...``、``rtmp://...``、``http://...``（MJPEG/HTTP 流）
- 本地视频文件：``E:\\demo.mp4``（常用于无摄像头时演示或回放）

核心能力：
- 后台线程取帧 → YOLO26 检测 → 画框 → 输出最新 JPEG（Flask MJPEG 流 / Gradio 轮询共用）
- 连续 ``alarm_frames`` 帧检出烟头触发报警，按 ``cooldown`` 秒去抖，保存抓拍图 + JSONL 事件记录
- 断线自动重连；线程安全，可与 Flask JSON API、Gradio WebUI、命令行预览共用同一监控实例

用法：
    python camera.py --source 0                       # 本机摄像头 + 预览窗口
    python camera.py --source "rtsp://user:pass@192.168.1.64:554/Streaming/Channels/101"
    python camera.py --source E:\\demo.mp4 --no-window --duration 10
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import uuid
from collections import deque
from datetime import datetime
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
from PIL import Image, ImageDraw

import notify
from config import (
    CAMERA_ALARM_COOLDOWN,
    CAMERA_ALARM_FRAMES,
    CAMERA_DEFAULT_CONF,
    CAMERA_DEFAULT_SOURCE,
    CAMERA_EVENT_DIR,
    CAMERA_IMGSZ,
    CAMERA_JPEG_QUALITY,
    CAMERA_RECONNECT_DELAY,
    DEFAULT_IOU,
    OUTPUT_DIR,
)
from detector import _get_font, annotate_image, get_detector, validate_thresholds

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".m4v", ".ts", ".wmv", ".mpg", ".mpeg"}
STREAM_SCHEMES = ("rtsp://", "rtsps://", "rtmp://", "http://", "https://", "udp://", "tcp://")
PLACEHOLDER_SIZE = (960, 540)
IMGSZ_CHOICES = (320, 416, 512, 640, 800, 960, 1280)


class CameraError(RuntimeError):
    """摄像头模块基础异常。"""


class CameraSourceError(CameraError):
    """视频源无法识别或不存在。"""


class CameraParameterError(CameraError):
    """摄像头参数不合法。"""


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def _iso(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(ts) if ts else datetime.now()
    return dt.astimezone().isoformat(timespec="seconds")


def _mask_url(text: str) -> str:
    """隐藏 RTSP/HTTP 地址中的密码，避免在状态与日志中泄露。"""
    return re.sub(r"(rtsp[s]?://[^:/@\s]+:)[^@\s]+@", r"\1***@", text)


def parse_source(source: Any) -> tuple[int | str, str]:
    """解析视频源，返回 (OpenCV 可用的源对象, 类型: webcam/video/stream)。"""
    if isinstance(source, bool):
        raise CameraSourceError("视频源不能是布尔值")
    if isinstance(source, int):
        if source < 0:
            raise CameraSourceError("摄像头编号必须是非负整数（如 0、1）")
        return source, "webcam"

    text = str(source if source is not None else "").strip().strip('"').strip("'")
    if not text:
        raise CameraSourceError("视频源不能为空，请输入摄像头编号（如 0）、RTSP 地址或本地视频路径")
    if text.isdigit():
        return int(text), "webcam"
    low = text.lower()
    if low in {"webcam", "camera", "usb"}:
        return 0, "webcam"
    if low.startswith(STREAM_SCHEMES):
        return text, "stream"

    p = Path(text).expanduser()
    if p.exists() and p.is_file():
        return str(p.resolve()), "video"
    if p.suffix.lower() in VIDEO_SUFFIXES:
        raise CameraSourceError(f"视频文件不存在: {text}")
    raise CameraSourceError(
        "无法识别的视频源：请输入摄像头编号（如 0）、RTSP/HTTP 地址，或已存在的本地视频文件路径"
    )


def _source_label(source_obj: int | str, source_type: str) -> str:
    if source_type == "webcam":
        return f"摄像头 {source_obj}"
    if source_type == "stream":
        return _mask_url(str(source_obj))
    return Path(str(source_obj)).name


@lru_cache(maxsize=12)
def placeholder_jpeg(text: str = "摄像头未启动", sub: str = "") -> bytes:
    """生成一张深色占位图（JPEG 字节），用于未出帧时的 MJPEG 流与 WebUI 预览。"""
    w, h = PLACEHOLDER_SIZE
    img = Image.new("RGB", (w, h), (16, 24, 36))
    draw = ImageDraw.Draw(img)
    # 简单网格背景，和 WebUI 深色 Hero 风格呼应
    for x in range(0, w, 48):
        draw.line([(x, 0), (x, h)], fill=(27, 38, 54), width=1)
    for y in range(0, h, 48):
        draw.line([(0, y), (w, y)], fill=(27, 38, 54), width=1)
    # 中央圆形图标（红点 + 摄像机轮廓）
    cx, cy = w // 2, h // 2 - 66
    draw.ellipse([cx - 46, cy - 46, cx + 46, cy + 46], outline=(230, 46, 46), width=5)
    draw.ellipse([cx - 18, cy - 18, cx + 18, cy + 18], fill=(230, 46, 46))
    draw.rounded_rectangle([cx - 66, cy - 14, cx - 52, cy + 34], radius=5, fill=(120, 136, 158))

    title_font = _get_font(30)
    sub_font = _get_font(18)
    lines = [line for line in str(text).splitlines() if line.strip()] or ["摄像头未启动"]
    y = h // 2 + 12
    for i, line in enumerate(lines):
        font = title_font if i == 0 else sub_font
        bbox = draw.textbbox((0, 0), line, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(((w - tw) / 2, y), line, font=font, fill=(245, 240, 232) if i == 0 else (150, 164, 184))
        y += th + 16
    if sub:
        bbox = draw.textbbox((0, 0), sub, font=sub_font)
        draw.text(((w - (bbox[2] - bbox[0])) / 2, y + 6), sub, font=sub_font, fill=(120, 136, 158))
    # 左上角品牌小字
    draw.text((26, 22), "CIGARETTE BUTT DETECTION", font=_get_font(14), fill=(120, 136, 158))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=86)
    return buf.getvalue()


def placeholder_image(text: str = "摄像头未启动", sub: str = "") -> Image.Image:
    """占位图的 PIL 版本（WebUI Image 组件使用）。"""
    return Image.open(BytesIO(placeholder_jpeg(text, sub))).convert("RGB")


def _open_capture(source_obj: int | str, source_type: str) -> cv2.VideoCapture:
    """打开视频源；本机摄像头在 Windows 优先 DirectShow，网络流设置超时。"""
    if source_type == "webcam":
        cap = None
        if sys.platform.startswith("win"):
            cap = cv2.VideoCapture(int(source_obj), cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = None
        if cap is None:
            cap = cv2.VideoCapture(int(source_obj))
        if not cap.isOpened():
            cap.release()
            raise CameraSourceError(
                f"无法打开摄像头 {source_obj}，请检查设备是否被其他程序占用，或系统相机权限是否允许桌面应用访问"
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    # 网络流设置连接/读取超时，避免断网时线程长期卡死
    if source_type == "stream":
        params = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000,
        ]
        try:
            cap = cv2.VideoCapture(str(source_obj), cv2.CAP_FFMPEG, params)
        except Exception:
            cap = cv2.VideoCapture(str(source_obj))
    else:
        cap = cv2.VideoCapture(str(source_obj))
    if not cap.isOpened():
        cap.release()
        raise CameraSourceError(f"无法打开视频源: {_mask_url(str(source_obj))}")
    if source_type == "stream":
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
    return cap


# ---------------------------------------------------------------------------
# 监控主体
# ---------------------------------------------------------------------------
class CameraMonitor:
    """后台线程逐个视频帧检测烟头，提供最新画面与报警事件。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._source_raw: Any = CAMERA_DEFAULT_SOURCE
        self._source_obj: int | str = 0
        self._source_type = "webcam"
        self._source_label = "摄像头 0"
        self._conf = float(CAMERA_DEFAULT_CONF)
        self._iou = float(DEFAULT_IOU)
        self._imgsz = int(CAMERA_IMGSZ)
        self._alarm_frames = int(CAMERA_ALARM_FRAMES)
        self._cooldown = float(CAMERA_ALARM_COOLDOWN)
        self._loop_video = True

        self._state = "idle"  # idle / connecting / running / reconnecting / ended / stopped / error
        self._connected = False
        self._last_error: str | None = None
        self._started_at: str | None = None

        self._latest_jpeg: bytes | None = None
        self._latest_ts = 0.0
        self._frame_seq = 0

        self._events: deque[dict] = deque(maxlen=50)
        self._frames = 0
        self._frames_with_det = 0
        self._total_dets = 0
        self._last_count = 0
        self._last_conf = 0.0
        self._last_infer_ms = 0.0
        self._fps = 0.0
        self._prev_frame_ts: float | None = None
        self._streak = 0
        self._alarm_count = 0
        self._last_alarm: dict | None = None
        self._last_alarm_ts = 0.0
        self._last_frame_at = 0.0
        # 浏览器端摄像头（每台电脑/手机用自己的摄像头）上报的报警：按来源做冷却去抖
        self._client_alarm_ts: dict[str, float] = {}
        self._client_alarm_count = 0

    # ------------------------------------------------------------------ 生命周期
    @property
    def running(self) -> bool:
        t = self._thread
        return bool(t is not None and t.is_alive())

    def start(
        self,
        source: Any = None,
        conf: Any = None,
        iou: Any = None,
        imgsz: Any = None,
        alarm_frames: Any = None,
        cooldown: Any = None,
        loop_video: bool = True,
    ) -> dict[str, Any]:
        """（重新）启动监控。若已在运行会先停止旧线程，再按新参数启动。"""
        src_raw = self._source_raw if source is None else source
        src_obj, src_type = parse_source(src_raw)
        conf_f, iou_f = validate_thresholds(
            self._conf if conf is None else conf,
            self._iou if iou is None else iou,
        )
        try:
            imgsz_i = int(self._imgsz if imgsz is None else imgsz)
        except (TypeError, ValueError) as exc:
            raise CameraParameterError(f"imgsz 仅支持 {'/'.join(map(str, IMGSZ_CHOICES))} 之一") from exc
        if imgsz_i not in IMGSZ_CHOICES:
            raise CameraParameterError(f"imgsz 仅支持 {'/'.join(map(str, IMGSZ_CHOICES))} 之一（默认 {CAMERA_IMGSZ}）")
        try:
            af = int(self._alarm_frames if alarm_frames is None else alarm_frames)
        except (TypeError, ValueError) as exc:
            raise CameraParameterError("alarm_frames 必须是 1~60 的整数") from exc
        if not 1 <= af <= 60:
            raise CameraParameterError("alarm_frames 需在 1~60 之间（连续多少帧检出后触发报警）")
        try:
            cd = float(self._cooldown if cooldown is None else cooldown)
        except (TypeError, ValueError) as exc:
            raise CameraParameterError("cooldown 必须是 0~3600 之间的数字") from exc
        if not 0.0 <= cd <= 3600.0:
            raise CameraParameterError("cooldown 需在 0~3600 秒之间（报警去抖间隔）")

        # 停止旧线程（不覆盖新配置）
        self._stop_worker(mark_state=False)

        with self._lock:
            self._source_raw = src_raw
            self._source_obj = src_obj
            self._source_type = src_type
            self._source_label = _source_label(src_obj, src_type)
            self._conf = conf_f
            self._iou = iou_f
            self._imgsz = imgsz_i
            self._alarm_frames = af
            self._cooldown = cd
            self._loop_video = bool(loop_video)

            self._state = "connecting"
            self._connected = False
            self._last_error = None
            self._started_at = _iso()
            self._latest_jpeg = None
            self._latest_ts = 0.0
            self._frame_seq = 0
            self._events.clear()
            self._frames = 0
            self._frames_with_det = 0
            self._total_dets = 0
            self._last_count = 0
            self._last_conf = 0.0
            self._last_infer_ms = 0.0
            self._fps = 0.0
            self._prev_frame_ts = None
            self._streak = 0
            self._alarm_count = 0
            self._last_alarm = None
            self._last_alarm_ts = 0.0
            self._last_frame_at = 0.0

            stop_event = threading.Event()
            self._stop_event = stop_event
            cfg = {
                "source_obj": src_obj,
                "source_type": src_type,
                "source_label": self._source_label,
                "conf": conf_f,
                "iou": iou_f,
                "imgsz": imgsz_i,
                "alarm_frames": af,
                "cooldown": cd,
                "loop_video": bool(loop_video),
                "reconnect_delay": float(CAMERA_RECONNECT_DELAY),
                "jpeg_quality": int(CAMERA_JPEG_QUALITY),
            }
            thread = threading.Thread(
                target=self._run, args=(cfg, stop_event), name="camera-monitor", daemon=True
            )
            self._thread = thread
            thread.start()
        return self.get_status()

    def stop(self) -> dict[str, Any]:
        """停止监控并释放摄像头/视频源。"""
        self._stop_worker(mark_state=True)
        with self._lock:
            self._latest_jpeg = None
            self._frame_seq = 0
        return self.get_status()

    def _stop_worker(self, mark_state: bool = True) -> None:
        with self._lock:
            ev = self._stop_event
            t = self._thread
        if ev is not None:
            ev.set()
        if t is not None and t.is_alive() and t is not threading.current_thread():
            # 本机摄像头/视频文件读帧很快退出；网络流设置了 5 秒读取超时，稍等即可
            t.join(timeout=6.0)
        with self._lock:
            # 即使旧线程仍在收尾（例如首次加载模型），也立即解绑，旧线程的写回均以 stop_event 校验
            if self._thread is t:
                self._thread = None
            self._connected = False
            if mark_state and self._state in ("running", "connecting", "reconnecting"):
                self._state = "stopped"

    # ------------------------------------------------------------------ 后台线程
    def _run(self, cfg: dict[str, Any], stop_event: threading.Event) -> None:
        src_type = cfg["source_type"]
        reconnect_delay = max(0.2, float(cfg["reconnect_delay"]))
        detector = None
        while not stop_event.is_set():
            if detector is None:
                try:
                    detector = get_detector()
                except Exception as exc:  # 模型未就绪
                    with self._lock:
                        if self._stop_event is stop_event:
                            self._state = "error"
                            self._last_error = f"模型未就绪: {exc}"
                            self._connected = False
                    return

            with self._lock:
                if self._stop_event is stop_event:
                    self._state = "connecting"
                    self._connected = False
            cap: cv2.VideoCapture | None = None
            try:
                cap = _open_capture(cfg["source_obj"], src_type)
            except Exception as exc:
                with self._lock:
                    if self._stop_event is stop_event:
                        self._last_error = str(exc)
                        self._connected = False
                        self._state = "error" if src_type == "video" else "reconnecting"
                if src_type == "video":
                    return
                if stop_event.wait(reconnect_delay):
                    return
                continue

            if stop_event.is_set():
                cap.release()
                return
            with self._lock:
                if self._stop_event is stop_event:
                    self._state = "running"
                    self._connected = True
                    self._last_error = None

            try:
                # 本地视频文件按原始帧率回放（否则 5fps 的视频会被 20+ fps 一口气抽干，画面闪跳、报警重复触发）；
                # 本机摄像头/网络流本身由设备节流，不需要额外等待
                frame_period = 0.0
                if src_type == "video":
                    try:
                        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    except Exception:
                        src_fps = 0.0
                    if 0.0 < src_fps <= 120.0:
                        frame_period = 1.0 / src_fps
                next_tick = time.perf_counter()
                while not stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        if src_type == "video" and cfg["loop_video"]:
                            # 视频文件循环回放
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ok, frame = cap.read()
                            if not ok or frame is None:
                                break
                        else:
                            break
                    self._process_frame(frame, detector, cfg, stop_event)
                    if frame_period:
                        next_tick += frame_period
                        delay = next_tick - time.perf_counter()
                        if delay > 0:
                            if stop_event.wait(delay):
                                break
                        else:
                            # 处理耗时超过帧间隔（例如 CPU 推理慢）时不追帧，直接从当前时刻重新计时
                            next_tick = time.perf_counter()
            except Exception as exc:  # 取流或处理异常 -> 重连
                with self._lock:
                    if self._stop_event is stop_event:
                        self._last_error = f"取流/处理异常: {exc}"
            finally:
                try:
                    cap.release()
                except Exception:
                    pass
                with self._lock:
                    if self._stop_event is stop_event:
                        self._connected = False

            if stop_event.is_set():
                break

            if src_type == "video":
                if not cfg["loop_video"]:
                    with self._lock:
                        if self._stop_event is stop_event:
                            self._state = "ended"
                    return
                with self._lock:
                    if self._stop_event is stop_event:
                        self._state = "reconnecting"
                        if not self._last_error:
                            self._last_error = "视频文件读取中断，正在重新打开"
                if stop_event.wait(reconnect_delay):
                    break
                continue

            # 本机/网络摄像头断流：自动重连
            with self._lock:
                if self._stop_event is stop_event:
                    self._state = "reconnecting"
                    if not self._last_error:
                        self._last_error = "视频源连接中断，正在自动重连..."
            if stop_event.wait(reconnect_delay):
                break

    def _process_frame(
        self, frame: np.ndarray, detector: Any, cfg: dict[str, Any], stop_event: threading.Event
    ) -> None:
        if stop_event.is_set():
            return
        now = time.perf_counter()
        # RGB PIL -> 复用 detector 的统一检测与画框
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        try:
            result = detector.detect(
                pil, conf=cfg["conf"], iou=cfg["iou"], imgsz=cfg.get("imgsz"), filename=cfg["source_label"]
            )
            annotated = annotate_image(pil, result["detections"], show_conf=True)
        except Exception as exc:
            with self._lock:
                if self._stop_event is stop_event:
                    self._last_error = f"检测异常: {exc}"
            return

        vis = np.ascontiguousarray(np.array(annotated)[:, :, ::-1])
        count = int(result["count"])
        max_conf = float(result.get("max_confidence") or 0.0)
        infer_ms = float(result.get("inference_ms") or 0.0)

        # 帧率（指数平滑）
        with self._lock:
            prev_ts = self._prev_frame_ts
            fps = self._fps
            streak = self._streak
            last_alarm_ts = self._last_alarm_ts
        if prev_ts is not None and now > prev_ts:
            inst = 1.0 / (now - prev_ts)
            fps = inst if fps <= 0 else fps * 0.85 + inst * 0.15
        streak = streak + 1 if count > 0 else 0

        # 视频帧序号（用于状态/事件）
        with self._lock:
            frame_index = self._frames + 1

        # 报警判定：连续 N 帧有检出 + 冷却去抖
        wall_now = time.time()
        trigger = (
            streak >= cfg["alarm_frames"]
            and (wall_now - last_alarm_ts) >= cfg["cooldown"]
        )
        event: dict[str, Any] | None = None
        event_committed = False
        if trigger:
            event = self._make_alarm_event(vis, count, max_conf, infer_ms, frame_index, cfg)
            with self._lock:
                if self._stop_event is stop_event:
                    self._alarm_count += 1
                    self._last_alarm_ts = wall_now
                    self._last_alarm = event
                    self._events.appendleft(event)
                    event_committed = True
            if event_committed:
                # 异步推送邮件/短信通知：仅入队，不阻塞取帧与检测；失败也不影响报警与抓拍
                try:
                    notify.notify_alarm(event)
                except Exception:
                    pass

        # 底部状态条（FPS / LIVE / ALARM）—— cv2.putText 仅支持 ASCII，中文源名不直接绘制
        if cfg["source_type"] == "webcam":
            hud_src = f"CAM {cfg['source_obj']}"
        elif cfg["source_type"] == "stream":
            hud_src = "NET STREAM"
        else:
            hud_src = "VIDEO"
        hud = f"{hud_src}  |  {'ALARM' if count > 0 else 'LIVE'}  |  {fps:.1f} FPS"
        h, w = vis.shape[:2]
        font_scale = max(0.45, min(0.8, w / 1400.0))
        (tw, th), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        bar_color = (38, 38, 210) if count > 0 else (34, 30, 16)
        cv2.rectangle(vis, (0, h - th - 16), (min(w, tw + 24), h), bar_color, -1)
        cv2.putText(
            vis, hud, (10, h - 8), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
            (255, 255, 255), 1, cv2.LINE_AA,
        )

        ok, buf = cv2.imencode(
            ".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg["jpeg_quality"])]
        )
        if not ok:
            return
        jpeg = bytes(buf)
        wall = time.time()
        with self._lock:
            if self._stop_event is not stop_event:
                return
            self._latest_jpeg = jpeg
            self._latest_ts = wall
            self._frame_seq += 1
            self._frames += 1
            if count > 0:
                self._frames_with_det += 1
            self._total_dets += count
            self._last_count = count
            self._last_conf = max_conf
            self._last_infer_ms = infer_ms
            self._fps = fps
            self._prev_frame_ts = now
            self._streak = streak
            self._last_frame_at = wall
            self._last_error = None

    def _make_alarm_event(
        self,
        vis: np.ndarray,
        count: int,
        max_conf: float,
        infer_ms: float,
        frame_index: int,
        cfg: dict[str, Any],
        event_extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """保存报警抓拍图并生成事件对象（同时追加到 JSONL 日志）。

        event_extra 用于浏览器端摄像头报警追加 client / conf / imgsz / 自定义 message 等字段。
        """
        now = datetime.now().astimezone()
        event: dict[str, Any] = {
            "event_id": uuid.uuid4().hex[:10],
            "timestamp": now.isoformat(timespec="seconds"),
            "source": cfg["source_label"],
            "source_type": cfg["source_type"],
            "count": count,
            "max_confidence": round(max_conf, 4),
            "frame_index": frame_index,
            "inference_ms": round(infer_ms, 2),
            "alarm_frames": cfg["alarm_frames"],
            "message": "连续多帧检测到烟头，触发报警，请及时清理并核查吸烟行为",
        }
        if event_extra:
            event.update(event_extra)
        try:
            event_dir = Path(CAMERA_EVENT_DIR)
            event_dir.mkdir(parents=True, exist_ok=True)
            fname = f"alarm_{now.strftime('%Y%m%d_%H%M%S_%f')[:-3]}.jpg"
            snap_path = event_dir / fname
            ok, snap_buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if ok:
                snap_path.write_bytes(bytes(snap_buf))
                try:
                    rel = snap_path.relative_to(OUTPUT_DIR).as_posix()
                except ValueError:
                    rel = f"camera_events/{fname}"
                event["snapshot"] = rel
                event["snapshot_file"] = str(snap_path)
            log_path = event_dir / "events.jsonl"
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        except Exception as exc:  # 落盘失败不影响实时画面
            event["snapshot_error"] = str(exc)
        return event

    def record_client_alarm(
        self,
        jpeg: bytes,
        count: int,
        max_conf: float,
        infer_ms: float = 0.0,
        *,
        source_label: str,
        alarm_frames: int = 3,
        cooldown: float = 30.0,
        client: str = "",
        conf: float | None = None,
        imgsz: int | None = None,
    ) -> dict[str, Any]:
        """记录浏览器端摄像头（每台电脑/手机用自己的摄像头）上报的报警。

        抓拍图（浏览器端回传的带框画面）保存到 CAMERA_EVENT_DIR 并追加 events.jsonl，
        同时放进事件队列，WebUI 的“报警事件记录 / 最近报警抓拍”和 /api/camera/events 都能看到；
        按 source_label（含客户端 IP）做冷却去抖，成功后调用 notify.notify_alarm 推送邮件/短信。
        """
        label = str(source_label or "浏览器摄像头").strip()[:80] or "浏览器摄像头"
        cooldown_f = max(0.0, float(cooldown or 0.0))
        with self._lock:
            now = time.time()
            last = self._client_alarm_ts.get(label, 0.0)
            if cooldown_f > 0 and (now - last) < cooldown_f:
                return {
                    "recorded": False,
                    "skipped": True,
                    "reason": "cooldown",
                    "retry_after": round(max(0.0, cooldown_f - (now - last)), 2),
                }
            self._client_alarm_ts[label] = now
            frame_index = self._frames

        vis = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if vis is None:
            with self._lock:  # 无效图片不占用冷却名额
                self._client_alarm_ts.pop(label, None)
            raise CameraParameterError("报警抓拍图无法解码，image 需为有效的 JPG/PNG base64")

        cfg = {
            "source_label": label,
            "source_type": "client_browser",
            "alarm_frames": max(1, min(60, int(alarm_frames or 1))),
        }
        extra: dict[str, Any] = {
            "client": str(client or "")[:120],
            "message": "浏览器端（当前设备）摄像头连续多帧检测到烟头，触发报警，请及时清理并核查吸烟行为",
        }
        if conf is not None:
            extra["conf"] = round(float(conf), 3)
        if imgsz is not None:
            extra["imgsz"] = int(imgsz)
        event = self._make_alarm_event(
            vis, int(count), float(max_conf), float(infer_ms), int(frame_index), cfg, event_extra=extra
        )
        with self._lock:
            self._events.appendleft(event)
            self._client_alarm_count += 1
        # 异步推送邮件/短信通知：仅入队，不阻塞请求；失败也不影响报警记录
        try:
            notify.notify_alarm(event)
        except Exception:
            pass
        return {"recorded": True, "skipped": False, "event": event}

    # ------------------------------------------------------------------ 读取
    def get_latest_jpeg(self) -> tuple[bytes | None, int]:
        with self._lock:
            return self._latest_jpeg, self._frame_seq

    def iter_mjpeg(self, fps_limit: float = 15.0) -> Iterator[bytes]:
        """MJPEG 流生成器：等待新帧时补占位图；监控停止后结束。"""
        min_interval = 1.0 / max(1.0, float(fps_limit))
        last_seq = -1
        wait_text = "正在连接视频源..." if self.get_status()["state"] != "stopped" else "摄像头未启动"
        while self.running:
            jpeg, seq = self.get_latest_jpeg()
            if jpeg is None:
                jpeg = placeholder_jpeg(wait_text, "首次出帧可能需要 1~3 秒")
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpeg)).encode()
                    + b"\r\n\r\n"
                    + jpeg
                    + b"\r\n"
                )
                time.sleep(0.25)
                continue
            if seq == last_seq:
                time.sleep(min_interval / 2)
                continue
            last_seq = seq
            yield (
                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                + str(len(jpeg)).encode()
                + b"\r\n\r\n"
                + jpeg
                + b"\r\n"
            )
            time.sleep(min_interval)

    def get_events(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(ev) for ev in list(self._events)[: max(1, int(limit))]]

    def get_status(self, include_events: bool = True) -> dict[str, Any]:
        with self._lock:
            now = time.time()
            running = self.running
            fps = round(self._fps, 1)
            status: dict[str, Any] = {
                "success": True,
                "running": running,
                "state": self._state,
                "connected": bool(self._connected),
                "source": self._source_label,
                "source_type": self._source_type,
                "conf": self._conf,
                "iou": self._iou,
                "imgsz": self._imgsz,
                "alarm_frames": self._alarm_frames,
                "cooldown": self._cooldown,
                "loop_video": self._loop_video,
                "fps": fps,
                "frames_processed": self._frames,
                "frames_with_detection": self._frames_with_det,
                "detection_rate": round(self._frames_with_det / self._frames, 4) if self._frames else 0.0,
                "total_detections": self._total_dets,
                "last_count": self._last_count,
                "last_confidence": round(self._last_conf, 4),
                "last_inference_ms": round(self._last_infer_ms, 2),
                "alarm_active": bool(self._connected and self._streak >= self._alarm_frames),
                "detection_streak": self._streak,
                "alarm_count": self._alarm_count,
                "client_alarm_count": self._client_alarm_count,
                "last_alarm": dict(self._last_alarm) if self._last_alarm else None,
                "started_at": self._started_at,
                "last_frame_at": _iso(self._last_frame_at) if self._last_frame_at else None,
                "since_last_frame_s": round(now - self._last_frame_at, 2) if self._last_frame_at else None,
                "event_dir": str(CAMERA_EVENT_DIR),
                "last_error": self._last_error,
            }
            if include_events:
                status["events"] = [dict(ev) for ev in list(self._events)[:20]]
            return status


# ---------------------------------------------------------------------------
# 全局单例与便捷函数
# ---------------------------------------------------------------------------
_camera: CameraMonitor | None = None
_camera_lock = threading.Lock()


def get_camera() -> CameraMonitor:
    """线程安全的全局摄像头监控实例（Flask / Gradio 共用）。"""
    global _camera
    if _camera is None:
        with _camera_lock:
            if _camera is None:
                _camera = CameraMonitor()
    return _camera


def start_camera(
    source: Any = None,
    conf: Any = None,
    iou: Any = None,
    imgsz: Any = None,
    alarm_frames: Any = None,
    cooldown: Any = None,
    loop_video: bool = True,
) -> dict[str, Any]:
    """启动摄像头监控并返回状态。"""
    return get_camera().start(
        source=source, conf=conf, iou=iou, imgsz=imgsz, alarm_frames=alarm_frames,
        cooldown=cooldown, loop_video=loop_video,
    )


def stop_camera() -> dict[str, Any]:
    """停止摄像头监控并返回状态。"""
    return get_camera().stop()


def camera_status(include_events: bool = True) -> dict[str, Any]:
    return get_camera().get_status(include_events=include_events)


# ---------------------------------------------------------------------------
# 命令行入口：本机预览 / 无窗口运行
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="烟头检测摄像头实时监控（支持本机摄像头 / RTSP / 视频文件）"
    )
    parser.add_argument("--source", default=CAMERA_DEFAULT_SOURCE,
                        help="0/1=本机摄像头编号；rtsp://...；或本地视频文件路径")
    parser.add_argument("--conf", type=float, default=CAMERA_DEFAULT_CONF, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU, help="NMS IoU 阈值")
    parser.add_argument("--imgsz", type=int, default=CAMERA_IMGSZ,
                        help=f"推理输入尺寸，默认 {CAMERA_IMGSZ}（可选 {'/'.join(map(str, IMGSZ_CHOICES))}）")
    parser.add_argument("--alarm-frames", type=int, default=CAMERA_ALARM_FRAMES, help="连续多少帧检出后报警")
    parser.add_argument("--cooldown", type=float, default=CAMERA_ALARM_COOLDOWN, help="报警最短间隔（秒）")
    parser.add_argument("--no-loop", action="store_true", help="视频文件播完即结束，不循环")
    parser.add_argument("--no-window", action="store_true", help="不弹出 OpenCV 预览窗口（无界面/后台运行）")
    parser.add_argument("--duration", type=float, default=0.0, help="运行秒数，0 表示一直运行直到 q / Ctrl+C")
    args = parser.parse_args(argv)

    # 先加载模型，失败时立即提示
    try:
        det = get_detector()
        print(f"[模型] {det.weights.name} | 设备 {det.device} | 输入 {det.imgsz}")
    except Exception as exc:
        print(f"[错误] 模型加载失败: {exc}")
        return 1

    monitor = CameraMonitor()
    try:
        status = monitor.start(
            source=args.source, conf=args.conf, iou=args.iou, imgsz=args.imgsz,
            alarm_frames=args.alarm_frames, cooldown=args.cooldown,
            loop_video=not args.no_loop,
        )
    except Exception as exc:
        print(f"[错误] 启动失败: {exc}")
        return 1

    print(f"[启动] 视频源: {status['source']}（{status['source_type']}） | conf={status['conf']} imgsz={status['imgsz']} "
          f"| 连续 {status['alarm_frames']} 帧报警 | 冷却 {status['cooldown']:.0f}s")
    if not args.no_window:
        print("[提示] 预览窗口按 q 或 Esc 退出")
    print("[提示] 按 Ctrl+C 停止监控")

    started = time.time()
    last_print = 0.0
    seen: set[str] = set()
    code = 0
    try:
        while True:
            st = monitor.get_status()
            st["events"] = monitor.get_events(20)
            # 新报警逐条打印
            for ev in reversed(st["events"]):
                if ev.get("event_id") not in seen:
                    seen.add(ev.get("event_id"))
                    print(
                        f"[报警] {ev['timestamp']} | 源={ev['source']} | 检出 {ev['count']} 个烟头 "
                        f"| 最高置信度 {ev['max_confidence']:.2f} | 抓拍={ev.get('snapshot_file', '未保存')}"
                    )

            if not args.no_window:
                jpeg, _seq = monitor.get_latest_jpeg()
                if jpeg:
                    frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                    if frame is not None:
                        cv2.imshow("Cigarette Butt Camera Monitor", frame)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), 27):
                            break

            now = time.time()
            if now - last_print >= 3.0:
                print(
                    f"[状态] {st['state']} | 源={st['source']} | FPS={st['fps']} "
                    f"| 已处理 {st['frames_processed']} 帧 | 检出烟头 {st['total_detections']} 个 "
                    f"| 报警 {st['alarm_count']} 次"
                )
                last_print = now

            if st["state"] in ("ended", "error") and not st["running"]:
                if st.get("last_error"):
                    print(f"[错误] {st['last_error']}")
                code = 0 if st["state"] == "ended" else 1
                break
            if args.duration > 0 and now - started >= args.duration:
                break
            time.sleep(0.03)
    except KeyboardInterrupt:
        print("\n[退出] 收到中断信号")
    finally:
        if not args.no_window:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        final = monitor.stop()
        print(
            f"[汇总] 共处理 {final['frames_processed']} 帧，检出烟头 {final['total_detections']} 个，"
            f"报警 {final['alarm_count']} 次；抓拍与日志目录: {final['event_dir']}"
        )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
