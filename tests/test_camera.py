# -*- coding: utf-8 -*-
"""摄像头实时烟头检测模块与 API 自动化测试（使用本地合成视频源，无需真实摄像头）。

运行：
    python -m unittest tests.test_camera -v
"""
from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import urlparse

import cv2
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import notify  # noqa: E402
from api import app  # noqa: E402
from camera import (  # noqa: E402
    CAMERA_EVENT_DIR,
    CameraParameterError,
    CameraSourceError,
    camera_status,
    get_camera,
    parse_source,
    placeholder_jpeg,
    start_camera,
    stop_camera,
)
from config import CAMERA_IMGSZ, OUTPUT_DIR, SAMPLES_DIR  # noqa: E402
from detector import InvalidParameterError, get_detector  # noqa: E402


def _make_test_video(path: Path, loops: int = 3) -> Path:
    frames = sorted(SAMPLES_DIR.glob("sample_*.jpg"))
    if not frames:
        frames = sorted(SAMPLES_DIR.glob("*.jpg")) + sorted(SAMPLES_DIR.glob("*.JPG"))
    if not frames:
        raise unittest.SkipTest("缺少样例图片，无法合成测试视频")
    path.parent.mkdir(parents=True, exist_ok=True)  # 全新仓库无 outputs/ 时先建目录，否则 VideoWriter 打不开
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (960, 540))
    if not writer.isOpened():
        raise unittest.SkipTest("当前环境 OpenCV 无法写入 mp4 测试视频")
    for f in frames:
        im = cv2.imread(str(f))
        if im is None:
            continue
        im = cv2.resize(im, (960, 540))
        for _ in range(loops):
            writer.write(im)
    writer.release()
    if not path.exists() or path.stat().st_size == 0:
        raise unittest.SkipTest("合成测试视频失败")
    return path


def _wait_frames(min_frames: int = 3, timeout: float = 20.0) -> dict:
    deadline = time.time() + timeout
    st = camera_status()
    while time.time() < deadline:
        st = camera_status()
        if st["frames_processed"] >= min_frames and st["connected"]:
            return st
        time.sleep(0.15)
    raise AssertionError(
        f"等待摄像头出帧超时: state={st['state']} frames={st['frames_processed']} error={st.get('last_error')}"
    )


class CameraUnitTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 提前加载模型（首次加载约 10 秒），避免等待超时
        get_detector()
        cls.video = _make_test_video(OUTPUT_DIR / "_test_camera_input.mp4")

    @classmethod
    def tearDownClass(cls):
        stop_camera()
        try:
            cls.video.unlink(missing_ok=True)
        except Exception:
            pass

    def tearDown(self):
        try:
            stop_camera()
        except Exception:
            pass

    def test_01_parse_source(self):
        self.assertEqual(parse_source("0"), (0, "webcam"))
        self.assertEqual(parse_source(1), (1, "webcam"))
        self.assertEqual(parse_source("webcam"), (0, "webcam"))
        obj, typ = parse_source("rtsp://user:pass@192.168.1.64:554/Streaming/Channels/101")
        self.assertEqual(typ, "stream")
        self.assertTrue(str(obj).startswith("rtsp://"))
        obj, typ = parse_source(str(self.video))
        self.assertEqual(typ, "video")
        self.assertTrue(Path(str(obj)).exists())
        for bad in ["", "   ", -1, "nonsense_source_xyz", str(OUTPUT_DIR / "not_exists.mp4"), True]:
            with self.assertRaises(CameraSourceError, msg=f"应拒绝非法视频源: {bad!r}"):
                parse_source(bad)

    def test_02_placeholder_jpeg(self):
        raw = placeholder_jpeg("摄像头未启动", "测试占位")
        self.assertTrue(raw.startswith(b"\xff\xd8"))
        im = Image.open(__import__("io").BytesIO(raw))
        self.assertEqual(im.size, (960, 540))

    def test_03_invalid_parameters(self):
        monitor = get_camera()
        with self.assertRaises(InvalidParameterError):
            monitor.start(source="0", conf=1.5)
        with self.assertRaises(CameraSourceError):
            monitor.start(source="no_such_source_xyz")
        with self.assertRaises(CameraParameterError):
            monitor.start(source="0", alarm_frames=0)
        with self.assertRaises(CameraParameterError):
            monitor.start(source="0", cooldown=-5)
        with self.assertRaises(CameraParameterError):
            monitor.start(source="0", imgsz=999)
        self.assertFalse(monitor.running)

    def test_04_monitor_video_detection_and_alarm(self):
        st = start_camera(
            source=str(self.video), conf=0.25, alarm_frames=2, cooldown=1.0, loop_video=True
        )
        self.assertTrue(st["running"])
        self.assertEqual(st["source_type"], "video")
        self.assertEqual(st["imgsz"], CAMERA_IMGSZ)
        st = _wait_frames(3, timeout=20)
        self.assertEqual(st["state"], "running")
        self.assertTrue(st["connected"])
        self.assertGreater(st["fps"], 0)

        jpeg, seq = get_camera().get_latest_jpeg()
        self.assertIsNotNone(jpeg)
        self.assertGreater(seq, 0)
        self.assertTrue(jpeg.startswith(b"\xff\xd8"))
        self.assertGreater(st["total_detections"], 0, "合成样例视频应能检出烟头")
        self.assertGreaterEqual(st["alarm_count"], 1, "连续多帧检出应触发报警")
        self.assertIsNotNone(st["last_alarm"])
        events = get_camera().get_events(5)
        self.assertGreaterEqual(len(events), 1)
        ev = events[0]
        self.assertEqual(ev["source_type"], "video")
        self.assertGreaterEqual(ev["count"], 1)
        self.assertTrue(ev.get("snapshot"))
        snap = CAMERA_EVENT_DIR / Path(ev["snapshot"]).name
        self.assertTrue(snap.exists() and snap.stat().st_size > 1000)

        # 冷却去抖：1 秒内不应重复触发超过规则允许的次数（连续循环播放，等 2.5 秒仅多 1~2 次）
        count_before = st["alarm_count"]
        time.sleep(2.5)
        st2 = camera_status()
        self.assertGreaterEqual(st2["alarm_count"], count_before)
        self.assertLessEqual(
            st2["alarm_count"] - count_before, 4, "冷却 1 秒内不应出现刷屏式报警"
        )

        stopped = stop_camera()
        self.assertFalse(stopped["running"])
        self.assertEqual(stopped["state"], "stopped")
        self.assertFalse(get_camera().running)

    def test_05_alarm_dispatches_notify_hook(self):
        """报警触发后应调用通知入口（邮件/短信由 notify 模块异步发送）。"""
        calls = []

        def fake_notify(event):
            calls.append(dict(event))
            return {"queued": True, "channels": ["email"]}

        with mock.patch.object(notify, "notify_alarm", side_effect=fake_notify):
            st = start_camera(
                source=str(self.video), conf=0.25, alarm_frames=2, cooldown=1.0, loop_video=True
            )
            self.assertTrue(st["running"])
            _wait_frames(3, timeout=20)
            deadline = time.time() + 20
            while time.time() < deadline and camera_status()["alarm_count"] < 1:
                time.sleep(0.2)
            self.assertGreaterEqual(camera_status()["alarm_count"], 1, "连续多帧检出应触发报警")
            stop_camera()
        self.assertGreaterEqual(len(calls), 1, "报警应调用 notify.notify_alarm")
        ev = calls[0]
        self.assertGreaterEqual(ev["count"], 1)
        self.assertIn("event_id", ev)
        self.assertIn("snapshot", ev)
        self.assertIn("timestamp", ev)


class CameraApiTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        get_detector()
        cls.client = app.test_client()
        cls.video = _make_test_video(OUTPUT_DIR / "_test_camera_api_input.mp4", loops=2)

    @classmethod
    def tearDownClass(cls):
        stop_camera()
        try:
            cls.video.unlink(missing_ok=True)
        except Exception:
            pass

    def tearDown(self):
        try:
            stop_camera()
        except Exception:
            pass

    def test_01_camera_routes_listed(self):
        body = self.client.get("/").get_json()
        self.assertIn("POST /api/camera/start", body["endpoints"])
        self.assertIn("GET /api/camera/stream", body["endpoints"])
        ex = self.client.get("/api/example").get_json()
        self.assertIn("camera_examples", ex)

    def test_02_stream_requires_running(self):
        resp = self.client.get("/api/camera/stream")
        self.assertEqual(resp.status_code, 409)
        self.assertEqual(resp.get_json()["error"]["code"], "CAMERA_NOT_RUNNING")
        resp = self.client.get("/api/camera/frame")
        self.assertEqual(resp.status_code, 409)

    def test_03_invalid_start_parameters(self):
        resp = self.client.post("/api/camera/start", json={"source": "no_such_source_xyz"})
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["error"]["code"], "CAMERA_INVALID_SOURCE")
        resp = self.client.post("/api/camera/start", json={"source": str(self.video), "alarm_frames": 0})
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["error"]["code"], "INVALID_PARAMETER")
        resp = self.client.post("/api/camera/start", json={"source": str(self.video), "conf": 2.0})
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["error"]["code"], "INVALID_PARAMETER")
        resp = self.client.post("/api/camera/start", json={"source": str(self.video), "imgsz": 999})
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["error"]["code"], "INVALID_PARAMETER")

    def test_04_start_stream_frame_events_stop(self):
        resp = self.client.post(
            "/api/camera/start",
            json={
                "source": str(self.video),
                "conf": 0.25,
                "alarm_frames": 2,
                "cooldown": 1.0,
                "imgsz": 640,
                "loop": True,
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["success"])
        self.assertTrue(body["data"]["running"])
        self.assertEqual(body["data"]["source_type"], "video")
        self.assertEqual(body["data"]["imgsz"], 640)
        self.assertTrue(body["data"]["stream_url"].endswith("/api/camera/stream"))

        _wait_frames(3, 20)

        # 最新一帧
        frame = self.client.get("/api/camera/frame")
        self.assertEqual(frame.status_code, 200)
        self.assertEqual(frame.mimetype, "image/jpeg")
        self.assertTrue(frame.data.startswith(b"\xff\xd8"))

        # 状态与事件
        status = self.client.get("/api/camera/status").get_json()["data"]
        self.assertTrue(status["running"])
        self.assertGreater(status["frames_processed"], 0)
        self.assertGreater(status["total_detections"], 0)
        self.assertIsNotNone(status["last_frame_at"])

        events = self.client.get("/api/camera/events?limit=5").get_json()["data"]
        self.assertTrue(events["running"])
        self.assertGreaterEqual(events["count"], 1)
        ev = events["events"][0]
        self.assertIn("snapshot_url", ev)
        snap_path = urlparse(ev["snapshot_url"]).path
        snap_resp = self.client.get(snap_path)
        self.assertEqual(snap_resp.status_code, 200)
        self.assertEqual(snap_resp.mimetype, "image/jpeg")

        # 停止
        stop = self.client.post("/api/camera/stop")
        self.assertEqual(stop.status_code, 200)
        self.assertFalse(stop.get_json()["data"]["running"])
        self.assertEqual(stop.get_json()["data"]["state"], "stopped")

        # 停止后流接口恢复 409
        self.assertEqual(self.client.get("/api/camera/stream").status_code, 409)


if __name__ == "__main__":
    unittest.main(verbosity=2)
