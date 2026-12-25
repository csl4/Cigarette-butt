# -*- coding: utf-8 -*-
"""Flask JSON API：上传图片返回烟头检测结果（含可选标注图 Base64）。"""
from __future__ import annotations

import base64
import json
import time
import uuid
from datetime import datetime
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory, url_for
from werkzeug.exceptions import RequestEntityTooLarge

from camera import (
    CameraError,
    CameraParameterError,
    CameraSourceError,
    camera_status,
    get_camera,
    placeholder_jpeg,
    start_camera,
    stop_camera,
)
from config import (
    API_HOST,
    API_PORT,
    CAMERA_ALARM_COOLDOWN,
    CAMERA_ALARM_FRAMES,
    CAMERA_DEFAULT_CONF,
    CAMERA_DEFAULT_SOURCE,
    CAMERA_IMGSZ,
    DEFAULT_CONF,
    DEFAULT_IMGSZ,
    DEFAULT_IOU,
    display_host,
    MODEL_PATH,
    OUTPUT_DIR,
    PROJECT_ROOT,
)
from detector import (
    ALLOWED_EXTENSIONS,
    DetectorError,
    InvalidImageError,
    InvalidParameterError,
    ModelNotReadyError,
    decode_base64_image,
    encode_image_base64,
    get_detector,
    get_model_info,
    load_image,
    validate_thresholds,
)
from notify import get_notifier

API_VERSION = "1.0.0"
MAX_BATCH_FILES = 20
_TRUTHY = {"1", "true", "yes", "on", "y"}


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _request_id() -> str:
    return uuid.uuid4().hex[:12]


def _error(message: str, code: str, status: int, request_id: str | None = None):
    resp = jsonify(
        {
            "success": False,
            "error": {"code": code, "message": message},
            "request_id": request_id or _request_id(),
            "timestamp": _now_iso(),
        }
    )
    resp.status_code = status
    return resp


def _param(name: str, default, body: dict | None = None):
    """按 multipart/form -> JSON body -> query string 的优先级取参数。"""
    if request.form and name in request.form:
        return request.form.get(name)
    if body is not None and name in body:
        return body.get(name)
    if name in request.args:
        return request.args.get(name)
    return default


def _as_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in _TRUTHY


def _parse_common(body: dict | None = None) -> tuple[float, float, int, bool, bool]:
    conf = _param("conf", DEFAULT_CONF, body)
    iou = _param("iou", DEFAULT_IOU, body)
    try:
        conf_f, iou_f = float(conf), float(iou)
    except (TypeError, ValueError) as exc:
        raise InvalidParameterError("conf 与 iou 必须是 0~1 之间的数字") from exc
    if not (0.0 < conf_f <= 1.0) or not (0.0 < iou_f <= 1.0):
        raise InvalidParameterError("conf 与 iou 必须满足 0 < 值 <= 1")
    try:
        imgsz = int(_param("imgsz", DEFAULT_IMGSZ, body))
    except (TypeError, ValueError) as exc:
        raise InvalidParameterError("imgsz 必须是正整数") from exc
    if imgsz < 320 or imgsz > 1280:
        raise InvalidParameterError("imgsz 需在 320~1280 之间")
    save = _as_bool(_param("save", False, body), False)
    return_image = _as_bool(_param("return_image", True, body), True)
    return conf_f, iou_f, imgsz, save, return_image


def _check_extension(filename: str | None) -> str:
    name = Path(filename or "upload.jpg").name or "upload.jpg"
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise InvalidImageError(
            f"不支持的图片格式 {ext or '(无扩展名)'}，仅支持 JPG / JPEG / PNG / BMP / WEBP"
        )
    return name


def _run_detection(image, filename: str, conf: float, iou: float, imgsz: int,
                   save: bool, return_image: bool) -> dict:
    detector = get_detector()
    t0 = time.perf_counter()
    annotated, result = detector.detect_and_annotate(
        image, conf=conf, iou=iou, imgsz=imgsz, filename=filename
    )
    total_ms = (time.perf_counter() - t0) * 1000.0

    result["request_id"] = _request_id()
    result["timestamp"] = _now_iso()
    result["total_ms"] = round(total_ms, 2)
    result["source"] = {"filename": filename}

    annotated_url = None
    if save or return_image:
        if save:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            out_name = f"det_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.jpg"
            annotated.save(OUTPUT_DIR / out_name, format="JPEG", quality=92)
            annotated_url = url_for("serve_output", filename=out_name, _external=True)
        result["annotated_url"] = annotated_url
        result["annotated_image"] = encode_image_base64(annotated) if return_image else None
    else:
        result["annotated_url"] = None
        result["annotated_image"] = None
    return result


def create_api_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32 MB
    app.config["JSON_AS_ASCII"] = False
    try:
        app.json.ensure_ascii = False
    except Exception:
        pass

    try:
        from flask_cors import CORS

        CORS(app, resources={r"/*": {"origins": "*"}})
    except Exception:  # pragma: no cover
        pass

    # 尝试在服务启动时加载模型；失败时服务仍可启动，由 /health 报告异常
    startup_error: str | None = None
    try:
        get_detector()
    except Exception as exc:
        startup_error = str(exc)

    def _health_payload() -> dict:
        payload = {
            "success": False,
            "status": "degraded",
            "service": "cigarette-butt-detection-api",
            "version": API_VERSION,
            "timestamp": _now_iso(),
            "model": {
                "name": "YOLO26n-cig_butt",
                "weights": MODEL_PATH.name,
                "weights_exists": MODEL_PATH.exists(),
                "device": None,
                "imgsz": None,
            },
        }
        try:
            det = get_detector()
            payload["success"] = True
            payload["status"] = "ok"
            payload["model"].update(
                {
                    "device": det.device,
                    "imgsz": det.imgsz,
                    "loaded_at": det.loaded_at,
                    "weights_exists": True,
                }
            )
        except Exception as exc:
            payload["error"] = {"code": "MODEL_NOT_READY", "message": str(exc)}
        return payload

    def _enrich_camera_status(status: dict) -> dict:
        """给摄像头状态里的报警事件补充可访问的抓拍 URL 与接口地址。"""
        data = dict(status)

        def _abs(rel: str | None) -> str | None:
            return url_for("serve_output", filename=rel, _external=True) if rel else None

        events = []
        for ev in data.get("events", []) or []:
            item = dict(ev)
            if item.get("snapshot"):
                item["snapshot_url"] = _abs(item["snapshot"])
            events.append(item)
        if "events" in data:
            data["events"] = events
        if data.get("last_alarm"):
            alarm = dict(data["last_alarm"])
            if alarm.get("snapshot"):
                alarm["snapshot_url"] = _abs(alarm["snapshot"])
            data["last_alarm"] = alarm
        data["stream_url"] = url_for("camera_stream", _external=True)
        data["frame_url"] = url_for("camera_frame", _external=True)
        data["status_url"] = url_for("camera_status_api", _external=True)
        return data

    @app.errorhandler(RequestEntityTooLarge)
    def handle_413(_e):
        return _error("上传内容过大，单次请求不能超过 32MB", "PAYLOAD_TOO_LARGE", 413)

    @app.errorhandler(404)
    def handle_404(_e):
        return _error("接口不存在，请访问 GET / 查看可用接口", "NOT_FOUND", 404)

    @app.errorhandler(405)
    def handle_405(_e):
        return _error("请求方法不允许", "METHOD_NOT_ALLOWED", 405)

    @app.errorhandler(500)
    def handle_500(_e):
        return _error("服务内部错误", "INTERNAL_ERROR", 500)

    @app.route("/", methods=["GET"])
    def index():
        return jsonify(
            {
                "service": "烟头检测 Flask JSON API",
                "version": API_VERSION,
                "model": "YOLO26n (cig_butt)",
                "endpoints": {
                    "GET /health": "服务与模型健康检查",
                    "GET /api/model": "模型信息与验证集指标",
                    "POST /api/detect": "multipart/form-data 上传图片（字段 image/file），返回 JSON",
                    "POST /api/detect/base64": "JSON 传入 base64 图片，返回 JSON",
                    "POST /api/detect/batch": "multipart/form-data 多图批量检测（字段 images）",
                    "GET /api/example": "查看调用示例",
                    "POST /api/camera/start": "启动摄像头/视频流实时监控（JSON: source/conf/iou/imgsz/alarm_frames/cooldown/loop）",
                    "POST /api/camera/stop": "停止摄像头实时监控",
                    "GET /api/camera/status": "查看监控状态、帧率、报警次数与最近事件",
                    "GET /api/camera/stream": "MJPEG 实时画面流（带检测框与报警角标）",
                    "GET /api/camera/frame": "获取最新一帧带框 JPEG 图片",
                    "GET /api/camera/events": "查看最近报警事件与抓拍图链接",
                    "POST /api/camera/client-alarm": "浏览器端（各电脑/手机自己的摄像头）报警上报：保存抓拍、记录事件并推送通知（JSON: image/count/max_confidence/cooldown...）",
                    "GET /api/notify/status": "查看报警通知（邮件/短信）渠道配置与发送记录",
                    "POST /api/notify/test": "发送一条测试通知，验证邮件/短信渠道是否可用",
                },
                "quick_example": f"curl -X POST -F \"image=@test.jpg\" -F \"conf=0.25\" http://{display_host(API_HOST)}:{API_PORT}/api/detect",
            }
        )

    @app.route("/health", methods=["GET"])
    def health():
        payload = _health_payload()
        resp = jsonify(payload)
        resp.status_code = 200 if payload["success"] else 503
        return resp

    @app.route("/api/model", methods=["GET"])
    def model_info():
        info = get_model_info()
        try:
            det = get_detector()
            info["runtime"] = {"device": det.device, "imgsz": det.imgsz, "loaded_at": det.loaded_at}
        except Exception as exc:
            info["runtime"] = {"error": str(exc)}
        return jsonify({"success": True, "data": info, "timestamp": _now_iso()})

    @app.route("/api/example", methods=["GET"])
    def example():
        base = request.host_url.rstrip("/")
        return jsonify(
            {
                "multipart_curl": (
                    f'curl -X POST -F "image=@sample.jpg" -F "conf=0.25" -F "return_image=1" {base}/api/detect'
                ),
                "base64_curl": (
                    f"curl -X POST -H \"Content-Type: application/json\" "
                    f"-d '{{\"image\":\"data:image/jpeg;base64,...\",\"conf\":0.25}}' {base}/api/detect/base64"
                ),
                "python_requests": (
                    "import requests\n"
                    f"r = requests.post('{base}/api/detect', files={{'image': open('sample.jpg', 'rb')}}, data={{'conf': 0.25}})\n"
                    "print(r.json()['count'], r.json()['detections'])"
                ),
                "response_fields": {
                    "success": "bool，请求是否成功",
                    "count": "int，检测到的烟头数量",
                    "detected": "bool，是否发现烟头",
                    "alert": "str，中文预警信息",
                    "max_confidence": "float，最高置信度",
                    "detections[]": "id / class_id / class_name / class_name_cn / confidence / bbox_xyxy(像素) / bbox_xywh_norm(归一化中心点格式) / bbox_wh_px / area_ratio",
                    "annotated_image": "str|null，带框图片 data URL（return_image=1 时返回）",
                    "annotated_url": "str|null，保存到 outputs 后的访问地址（save=1 时返回）",
                    "inference_ms": "float，模型推理耗时(ms)",
                    "total_ms": "float，接口端到端耗时(ms)",
                },
                "camera_examples": {
                    "start_webcam": (
                        f'curl -X POST -H "Content-Type: application/json" '
                        f"-d '{{\"source\":\"0\",\"conf\":0.25,\"imgsz\":{CAMERA_IMGSZ},\"alarm_frames\":3,\"cooldown\":10}}' {base}/api/camera/start"
                    ),
                    "start_rtsp": (
                        f'curl -X POST -H "Content-Type: application/json" '
                        f"-d '{{\"source\":\"rtsp://user:pass@192.168.1.64:554/Streaming/Channels/101\"}}' {base}/api/camera/start"
                    ),
                    "live_stream": f"{base}/api/camera/stream  （浏览器地址栏或 <img src> 直接查看 MJPEG 实时画面）",
                    "status": f"{base}/api/camera/status",
                    "events": f"{base}/api/camera/events",
                    "stop": f'curl -X POST {base}/api/camera/stop',
                },
                "client_camera_examples": {
                    "note": "WebUI「我的摄像头」使用访问者自己电脑/手机的摄像头：浏览器定时把画面 POST /api/detect，连续检出后把带框抓拍 POST 到 /api/camera/client-alarm 记录并触发邮件/短信通知",
                    "client_alarm": (
                        f'curl -X POST -H "Content-Type: application/json" '
                        f"-d '{{\"image\":\"data:image/jpeg;base64,...\",\"count\":1,\"max_confidence\":0.88,"
                        f"\"alarm_frames\":3,\"cooldown\":30,\"conf\":0.25,\"imgsz\":640,\"client\":\"Windows · Chrome\"}}' "
                        f"{base}/api/camera/client-alarm"
                    ),
                },
                "notify_examples": {
                    "status": f"{base}/api/notify/status",
                    "test": f'curl -X POST {base}/api/notify/test',
                    "test_channel": (
                        f'curl -X POST -H "Content-Type: application/json" '
                        f"-d '{{\"channels\":[\"email\"]}}' {base}/api/notify/test"
                    ),
                    "note": "报警触发时自动推送；配置见项目根目录 notify_config.json 或环境变量（README 第 6.6 节）",
                },
            }
        )

    @app.route("/api/detect", methods=["POST"])
    def detect_multipart():
        rid = _request_id()
        file = request.files.get("image") or request.files.get("file")
        if file is None:
            return _error("缺少图片文件，请使用 multipart/form-data 上传字段 image 或 file", "MISSING_FILE", 400, rid)
        if not file or not file.filename:
            return _error("上传的文件为空或缺少文件名", "EMPTY_FILE", 400, rid)
        try:
            filename = _check_extension(file.filename)
            raw = file.read()
            if not raw:
                raise InvalidImageError("上传的图片内容为空")
            conf, iou, imgsz, save, return_image = _parse_common()
            img = load_image(raw)
            result = _run_detection(img, filename, conf, iou, imgsz, save, return_image)
            return jsonify(result)
        except InvalidParameterError as exc:
            return _error(str(exc), "INVALID_PARAMETER", 400, rid)
        except InvalidImageError as exc:
            return _error(str(exc), "INVALID_IMAGE", 400, rid)
        except ModelNotReadyError as exc:
            return _error(f"模型尚未就绪: {exc}", "MODEL_NOT_READY", 503, rid)
        except DetectorError as exc:
            return _error(str(exc), "DETECTION_FAILED", 500, rid)
        except Exception as exc:
            app.logger.exception("detect failed: %s", exc)
            return _error(f"检测失败: {exc}", "INTERNAL_ERROR", 500, rid)

    @app.route("/api/detect/base64", methods=["POST"])
    def detect_base64():
        rid = _request_id()
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return _error("请求体必须是 JSON 对象，例如 {\"image\": \"data:image/jpeg;base64,...\"}", "INVALID_JSON", 400, rid)
        try:
            if "image" not in body:
                raise InvalidImageError("缺少 image 字段")
            conf, iou, imgsz, save, return_image = _parse_common(body)
            img = decode_base64_image(body["image"])
            filename = str(body.get("filename") or "base64_image.jpg")
            filename = Path(filename).name
            result = _run_detection(img, filename, conf, iou, imgsz, save, return_image)
            result["source"] = {"filename": filename, "encoding": "base64"}
            return jsonify(result)
        except InvalidParameterError as exc:
            return _error(str(exc), "INVALID_PARAMETER", 400, rid)
        except InvalidImageError as exc:
            return _error(str(exc), "INVALID_IMAGE", 400, rid)
        except ModelNotReadyError as exc:
            return _error(f"模型尚未就绪: {exc}", "MODEL_NOT_READY", 503, rid)
        except DetectorError as exc:
            return _error(str(exc), "DETECTION_FAILED", 500, rid)
        except Exception as exc:
            app.logger.exception("detect base64 failed: %s", exc)
            return _error(f"检测失败: {exc}", "INTERNAL_ERROR", 500, rid)

    @app.route("/api/detect/batch", methods=["POST"])
    def detect_batch():
        rid = _request_id()
        files = request.files.getlist("images") or request.files.getlist("files") or request.files.getlist("image")
        if not files:
            return _error("缺少图片文件，请使用字段 images 上传一张或多张图片", "MISSING_FILE", 400, rid)
        if len(files) > MAX_BATCH_FILES:
            return _error(f"单次批量检测最多支持 {MAX_BATCH_FILES} 张图片", "TOO_MANY_FILES", 400, rid)
        try:
            conf, iou, imgsz, save, _ = _parse_common()
            return_image = _as_bool(_param("return_image", False), False)
        except InvalidParameterError as exc:
            return _error(str(exc), "INVALID_PARAMETER", 400, rid)

        results = []
        total_detections = 0
        started = time.perf_counter()
        for file in files:
            fname = Path(file.filename or "image.jpg").name
            try:
                _check_extension(fname)
                raw = file.read()
                if not raw:
                    raise InvalidImageError("文件内容为空")
                img = load_image(raw)
                res = _run_detection(img, fname, conf, iou, imgsz, save, return_image)
                total_detections += res["count"]
                results.append(res)
            except (InvalidImageError, DetectorError) as exc:
                results.append({"success": False, "filename": fname, "error": {"code": "INVALID_IMAGE", "message": str(exc)}})
            except Exception as exc:  # 单张失败不阻断整个批次
                app.logger.exception("batch item failed: %s", exc)
                results.append({"success": False, "filename": fname, "error": {"code": "INTERNAL_ERROR", "message": str(exc)}})

        ok_items = [r for r in results if r.get("success")]
        return jsonify(
            {
                "success": len(ok_items) > 0,
                "request_id": rid,
                "timestamp": _now_iso(),
                "thresholds": {"conf": conf, "iou": iou, "imgsz": imgsz},
                "total_images": len(files),
                "succeeded": len(ok_items),
                "failed": len(files) - len(ok_items),
                "images_with_detection": sum(1 for r in ok_items if r["count"] > 0),
                "total_detections": total_detections,
                "total_ms": round((time.perf_counter() - started) * 1000.0, 2),
                "results": results,
            }
        )

    # ------------------------------------------------------------------
    # 摄像头 / 视频流实时监控
    # ------------------------------------------------------------------
    @app.route("/api/camera/start", methods=["POST"])
    def camera_start():
        rid = _request_id()
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            body = request.form.to_dict(flat=True) if request.form else {}
        try:
            source = _param("source", CAMERA_DEFAULT_SOURCE, body)
            conf, iou = validate_thresholds(
                _param("conf", CAMERA_DEFAULT_CONF, body),
                _param("iou", DEFAULT_IOU, body),
            )
            raw_frames = _param("alarm_frames", CAMERA_ALARM_FRAMES, body)
            raw_cooldown = _param("cooldown", CAMERA_ALARM_COOLDOWN, body)
            try:
                alarm_frames = int(raw_frames)
            except (TypeError, ValueError) as exc:
                raise CameraParameterError("alarm_frames 必须是 1~60 的整数") from exc
            if not 1 <= alarm_frames <= 60:
                raise CameraParameterError("alarm_frames 需在 1~60 之间（连续多少帧检出后触发报警）")
            try:
                cooldown = float(raw_cooldown)
            except (TypeError, ValueError) as exc:
                raise CameraParameterError("cooldown 必须是 0~3600 之间的数字") from exc
            if not 0.0 <= cooldown <= 3600.0:
                raise CameraParameterError("cooldown 需在 0~3600 秒之间（报警去抖间隔）")
            loop_video = _as_bool(_param("loop", True, body), True)
            imgsz = _param("imgsz", None, body)

            status = start_camera(
                source=source, conf=conf, iou=iou, imgsz=imgsz, alarm_frames=alarm_frames,
                cooldown=cooldown, loop_video=loop_video,
            )
            return jsonify(
                {
                    "success": True,
                    "request_id": rid,
                    "timestamp": _now_iso(),
                    "message": "摄像头监控已启动",
                    "data": _enrich_camera_status(status),
                }
            )
        except InvalidParameterError as exc:
            return _error(str(exc), "INVALID_PARAMETER", 400, rid)
        except CameraParameterError as exc:
            return _error(str(exc), "INVALID_PARAMETER", 400, rid)
        except CameraSourceError as exc:
            return _error(str(exc), "CAMERA_INVALID_SOURCE", 400, rid)
        except ModelNotReadyError as exc:
            return _error(f"模型尚未就绪: {exc}", "MODEL_NOT_READY", 503, rid)
        except CameraError as exc:
            return _error(str(exc), "CAMERA_ERROR", 500, rid)
        except Exception as exc:
            app.logger.exception("camera start failed: %s", exc)
            return _error(f"启动摄像头监控失败: {exc}", "INTERNAL_ERROR", 500, rid)

    @app.route("/api/camera/stop", methods=["POST"])
    def camera_stop():
        rid = _request_id()
        try:
            status = stop_camera()
            return jsonify(
                {
                    "success": True,
                    "request_id": rid,
                    "timestamp": _now_iso(),
                    "message": "摄像头监控已停止",
                    "data": _enrich_camera_status(status),
                }
            )
        except Exception as exc:
            app.logger.exception("camera stop failed: %s", exc)
            return _error(f"停止摄像头监控失败: {exc}", "INTERNAL_ERROR", 500, rid)

    @app.route("/api/camera/status", methods=["GET"])
    def camera_status_api():
        try:
            status = camera_status(include_events=True)
            return jsonify(
                {
                    "success": True,
                    "timestamp": _now_iso(),
                    "data": _enrich_camera_status(status),
                }
            )
        except Exception as exc:
            app.logger.exception("camera status failed: %s", exc)
            return _error(f"获取摄像头状态失败: {exc}", "INTERNAL_ERROR", 500, _request_id())

    @app.route("/api/camera/events", methods=["GET"])
    def camera_events():
        try:
            raw_limit = request.args.get("limit", 20)
            try:
                limit = max(1, min(50, int(raw_limit)))
            except (TypeError, ValueError):
                limit = 20
            monitor = get_camera()
            events = []
            for ev in monitor.get_events(limit):
                item = dict(ev)
                if item.get("snapshot"):
                    item["snapshot_url"] = url_for("serve_output", filename=item["snapshot"], _external=True)
                events.append(item)
            st = monitor.get_status(include_events=False)
            return jsonify(
                {
                    "success": True,
                    "timestamp": _now_iso(),
                    "data": {
                        "events": events,
                        "count": len(events),
                        "alarm_count": st["alarm_count"],
                        "client_alarm_count": st.get("client_alarm_count", 0),
                        "running": st["running"],
                        "state": st["state"],
                    },
                }
            )
        except Exception as exc:
            app.logger.exception("camera events failed: %s", exc)
            return _error(f"获取报警事件失败: {exc}", "INTERNAL_ERROR", 500, _request_id())

    @app.route("/api/camera/client-alarm", methods=["POST"])
    def camera_client_alarm():
        """浏览器端摄像头（每台电脑/手机自己的摄像头）报警上报。

        请求 JSON：image（带框抓拍图 data URL 或 base64，必填）、count、max_confidence、
        alarm_frames、cooldown、conf、imgsz、infer_ms、client（可选描述）。
        服务端保存抓拍图、写入 events.jsonl 与事件队列（WebUI 事件表/画廊可见），并触发邮件/短信通知；
        同一来源在 cooldown 秒内重复上报会返回 skipped=true，不重复记录。
        """
        rid = _request_id()
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return _error(
                "请求体需为 JSON 对象：{\"image\": \"data:image/jpeg;base64,...\", \"count\": 1, \"max_confidence\": 0.88}",
                "INVALID_PARAMETER", 400, rid,
            )
        image = body.get("image")
        if not isinstance(image, str) or not image.strip():
            return _error("缺少 image 字段（浏览器端带框抓拍图，data URL 或纯 base64）", "MISSING_IMAGE", 400, rid)
        b64 = image.strip()
        if b64.startswith("data:") and "," in b64:
            b64 = b64.split(",", 1)[1]
        try:
            raw = base64.b64decode(b64, validate=False)
            if not raw:
                raise InvalidImageError("图片内容为空")
            if len(raw) > 8 * 1024 * 1024:
                raise InvalidImageError("抓拍图不能超过 8MB")
            load_image(raw)  # 校验可实际解码为图片
        except InvalidImageError as exc:
            return _error(f"image 不是有效的抓拍图: {exc}", "INVALID_IMAGE", 400, rid)
        except Exception:
            return _error("image 需为 base64 编码的抓拍图（可带 data:image/jpeg;base64, 前缀）", "INVALID_IMAGE", 400, rid)

        try:
            count = int(body.get("count", 0))
            alarm_frames = int(body.get("alarm_frames", CAMERA_ALARM_FRAMES))
            max_conf = float(body.get("max_confidence", 0.0) or 0.0)
            cooldown = float(body.get("cooldown", CAMERA_ALARM_COOLDOWN))
            infer_ms = float(body.get("infer_ms", 0.0) or 0.0)
        except (TypeError, ValueError) as exc:
            return _error("参数类型错误：count/alarm_frames 需为整数，max_confidence/cooldown/infer_ms 需为数字", "INVALID_PARAMETER", 400, rid)
        if count < 0 or count > 1000:
            return _error("count 需在 0~1000 之间", "INVALID_PARAMETER", 400, rid)
        if alarm_frames < 1 or alarm_frames > 60:
            return _error("alarm_frames 需在 1~60 之间", "INVALID_PARAMETER", 400, rid)
        if not (0.0 < max_conf <= 1.0):
            return _error("max_confidence 需在 0~1 之间（检出置信度上限）", "INVALID_PARAMETER", 400, rid)
        if not (0.0 <= cooldown <= 3600.0):
            return _error("cooldown 需在 0~3600 秒之间", "INVALID_PARAMETER", 400, rid)
        if not (0.0 <= infer_ms <= 60000.0):
            return _error("infer_ms 需在 0~60000 之间", "INVALID_PARAMETER", 400, rid)

        conf = body.get("conf")
        imgsz = body.get("imgsz")
        conf_f: float | None = None
        imgsz_i: int | None = None
        if conf is not None:
            try:
                conf_f = float(conf)
            except (TypeError, ValueError):
                return _error("conf 需为 0~1 之间的数字", "INVALID_PARAMETER", 400, rid)
            if not (0.0 < conf_f <= 1.0):
                return _error("conf 需在 0~1 之间", "INVALID_PARAMETER", 400, rid)
        if imgsz is not None:
            try:
                imgsz_i = int(imgsz)
            except (TypeError, ValueError):
                return _error("imgsz 需为 320~1280 之间的整数", "INVALID_PARAMETER", 400, rid)
            if not (320 <= imgsz_i <= 1280):
                return _error("imgsz 需在 320~1280 之间", "INVALID_PARAMETER", 400, rid)

        fwd = (request.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
        client_ip = fwd or request.remote_addr or "未知地址"
        client = str(body.get("client") or "").strip()[:120]
        source_label = f"浏览器摄像头 · {client_ip}"
        try:
            res = get_camera().record_client_alarm(
                raw, count=count, max_conf=max_conf, infer_ms=infer_ms,
                source_label=source_label, alarm_frames=alarm_frames, cooldown=cooldown,
                client=client, conf=conf_f, imgsz=imgsz_i,
            )
        except CameraParameterError as exc:
            return _error(str(exc), "INVALID_IMAGE", 400, rid)
        except Exception as exc:
            app.logger.exception("client alarm failed: %s", exc)
            return _error(f"记录客户端摄像头报警失败: {exc}", "INTERNAL_ERROR", 500, rid)

        if not res.get("recorded"):
            return jsonify(
                {
                    "success": True,
                    "request_id": rid,
                    "timestamp": _now_iso(),
                    "message": f"报警冷却中，{res.get('retry_after', 0)} 秒内不重复记录",
                    "data": {
                        "recorded": False,
                        "skipped": True,
                        "reason": res.get("reason", "cooldown"),
                        "retry_after": res.get("retry_after", 0),
                    },
                }
            )
        ev = dict(res["event"])
        data: dict = {"recorded": True, "skipped": False, "event": ev}
        if ev.get("snapshot"):
            data["snapshot_url"] = url_for("serve_output", filename=ev["snapshot"], _external=True)
        return jsonify(
            {
                "success": True,
                "request_id": rid,
                "timestamp": _now_iso(),
                "message": "浏览器端摄像头报警已记录并触发通知",
                "data": data,
            }
        )

    @app.route("/api/camera/frame", methods=["GET"])
    def camera_frame():
        try:
            monitor = get_camera()
            jpeg, _seq = monitor.get_latest_jpeg()
            if jpeg is None:
                st = monitor.get_status(include_events=False)
                if not monitor.running:
                    return _error(
                        "摄像头未启动，请先 POST /api/camera/start 启动监控",
                        "CAMERA_NOT_RUNNING", 409, _request_id(),
                    )
                jpeg = placeholder_jpeg("正在连接视频源...", "首次出帧可能需要 1~3 秒")
            resp = Response(jpeg, mimetype="image/jpeg")
            resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            return resp
        except Exception as exc:
            app.logger.exception("camera frame failed: %s", exc)
            return _error(f"获取实时画面失败: {exc}", "INTERNAL_ERROR", 500, _request_id())

    @app.route("/api/camera/stream", methods=["GET"])
    def camera_stream():
        try:
            monitor = get_camera()
            if not monitor.running:
                return _error(
                    "摄像头未启动，请先 POST /api/camera/start 启动监控",
                    "CAMERA_NOT_RUNNING", 409, _request_id(),
                )
            resp = Response(
                monitor.iter_mjpeg(fps_limit=15.0),
                mimetype="multipart/x-mixed-replace; boundary=frame",
            )
            resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            resp.headers["Pragma"] = "no-cache"
            resp.headers["X-Accel-Buffering"] = "no"
            return resp
        except Exception as exc:
            app.logger.exception("camera stream failed: %s", exc)
            return _error(f"打开实时画面流失败: {exc}", "INTERNAL_ERROR", 500, _request_id())

    @app.route("/api/notify/status", methods=["GET"])
    def notify_status():
        try:
            data = get_notifier().get_status()
            return jsonify({"success": True, "timestamp": _now_iso(), "data": data})
        except Exception as exc:
            app.logger.exception("notify status failed: %s", exc)
            return _error(f"获取通知状态失败: {exc}", "INTERNAL_ERROR", 500, _request_id())

    @app.route("/api/notify/test", methods=["POST"])
    def notify_test():
        rid = _request_id()
        body = request.get_json(silent=True)
        channels = None
        if isinstance(body, dict) and body.get("channels") is not None:
            raw = body.get("channels")
            if isinstance(raw, str):
                raw = [raw]
            if not isinstance(raw, list) or any(str(c) not in ("email", "sms") for c in raw):
                return _error(
                    "channels 仅支持 email / sms 组成的数组，例如 {\"channels\": [\"email\"]}",
                    "INVALID_PARAMETER", 400, rid,
                )
            channels = [str(c) for c in raw]
        try:
            result = get_notifier().send_test(channels=channels)
        except Exception as exc:
            app.logger.exception("notify test failed: %s", exc)
            return _error(f"发送测试通知失败: {exc}", "NOTIFY_FAILED", 500, rid)
        if result.get("reason") in ("not_configured", "not_ready", "disabled"):
            code = {
                "not_configured": "NOTIFY_NOT_CONFIGURED",
                "not_ready": "NOTIFY_NOT_CONFIGURED",
                "disabled": "NOTIFY_DISABLED",
            }[result["reason"]]
            return _error(result.get("message") or "通知渠道不可用", code, 400, rid)
        return jsonify(
            {
                "success": bool(result.get("success")),
                "request_id": rid,
                "timestamp": _now_iso(),
                "message": result.get("message", ""),
                "data": {
                    "dry_run": bool(result.get("dry_run")),
                    "results": result.get("results", []),
                    "channels": result.get("channels", []),
                },
            }
        )

    @app.route("/outputs/<path:filename>", methods=["GET"])
    def serve_output(filename: str):
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        return send_from_directory(OUTPUT_DIR, filename)

    return app


app = create_api_app()


if __name__ == "__main__":
    print(f"[Flask API] http://{API_HOST}:{API_PORT}")
    try:
        from waitress import serve

        serve(app, host=API_HOST, port=API_PORT, threads=8, ident="cigarette-butt-api")
    except ImportError:  # 未安装 waitress 时退回 Flask 内置服务器
        app.run(host=API_HOST, port=API_PORT, threaded=True, debug=False, use_reloader=False)
