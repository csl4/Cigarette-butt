# -*- coding: utf-8 -*-
"""「我的摄像头」（每台电脑 / 手机各自用自己的摄像头）后端与前端标记测试。

覆盖：
- POST /api/camera/client-alarm 记录浏览器端报警：保存带框抓拍、写入事件队列与 events.jsonl、触发通知
- 同一来源冷却去抖（skipped=true）、不同来源互不影响（X-Forwarded-For 区分）
- 参数校验：缺少 image / 非法图片 / count、max_confidence、alarm_frames、cooldown、conf、imgsz 越界
- 接口说明（/ 与 /api/example）登记 client-alarm
- WebUI「我的摄像头」面板 HTML/JS 关键标记与接口地址

运行：
    python -m unittest tests.test_client_camera -v
"""
from __future__ import annotations

import base64
import sys
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import notify  # noqa: E402
import webui  # noqa: E402
from api import app  # noqa: E402
from camera import get_camera  # noqa: E402
from config import API_PORT, CAMERA_EVENT_DIR, SAMPLES_DIR  # noqa: E402


def _sample_b64() -> str:
    files = sorted(SAMPLES_DIR.glob("sample_*.jpg")) or sorted(SAMPLES_DIR.glob("*.jpg"))
    if not files:
        raise unittest.SkipTest("缺少样例图片，无法构造报警抓拍")
    return base64.b64encode(files[0].read_bytes()).decode("ascii")


def _payload(b64: str, **over) -> dict:
    body = {
        "image": "data:image/jpeg;base64," + b64,
        "count": 2,
        "max_confidence": 0.87,
        "alarm_frames": 3,
        "cooldown": 60,
        "conf": 0.25,
        "imgsz": 640,
        "infer_ms": 120.5,
        "client": "Windows · Edge",
    }
    body.update(over)
    return body


class ClientCameraApiTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()
        cls.b64 = _sample_b64()
        cls.event_dir = Path(CAMERA_EVENT_DIR)
        cls.log_path = cls.event_dir / "events.jsonl"

    def _post(self, body, ip: str = "10.9.9.1"):
        return self.client.post(
            "/api/camera/client-alarm",
            json=body,
            headers={"X-Forwarded-For": ip},
        )

    def _events_count(self) -> int:
        return int(get_camera().get_status(include_events=False)["client_alarm_count"])

    def test_01_client_alarm_listed_in_endpoints(self):
        body = self.client.get("/").get_json()
        self.assertIn("POST /api/camera/client-alarm", body["endpoints"])
        ex = self.client.get("/api/example").get_json()
        self.assertIn("client_camera_examples", ex)
        self.assertIn("/api/camera/client-alarm", ex["client_camera_examples"]["client_alarm"])

    def test_02_records_event_snapshot_and_notify(self):
        before = self._events_count()
        calls: list[dict] = []

        def fake_notify(event):
            calls.append(event)

        with mock.patch.object(notify, "notify_alarm", side_effect=fake_notify):
            resp = self._post(_payload(self.b64), ip="10.9.9.2")
        self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True)[:300])
        j = resp.get_json()
        self.assertTrue(j["success"])
        data = j["data"]
        self.assertTrue(data["recorded"])
        self.assertFalse(data["skipped"])
        ev = data["event"]
        self.assertEqual(ev["source_type"], "client_browser")
        self.assertEqual(ev["count"], 2)
        self.assertAlmostEqual(ev["max_confidence"], 0.87, places=3)
        self.assertEqual(ev["client"], "Windows · Edge")
        self.assertEqual(ev["conf"], 0.25)
        self.assertEqual(ev["imgsz"], 640)
        self.assertEqual(ev["alarm_frames"], 3)
        self.assertAlmostEqual(ev["inference_ms"], 120.5, places=1)
        self.assertIn("10.9.9.2", ev["source"])
        self.assertIn("snapshot", ev)
        self.assertTrue(str(ev["snapshot"]).startswith("camera_events/"))
        # 抓拍可访问
        self.assertIn("snapshot_url", data)
        snap_path = urlparse(data["snapshot_url"]).path
        snap = self.client.get(snap_path)
        self.assertEqual(snap.status_code, 200)
        self.assertEqual(snap.mimetype, "image/jpeg")
        self.assertTrue(snap.data.startswith(b"\xff\xd8"))

        self.assertEqual(self._events_count(), before + 1, "客户端报警计数应 +1")
        # 事件队列与 /api/camera/events 可见
        top = self.client.get("/api/camera/events?limit=3").get_json()["data"]["events"][0]
        self.assertEqual(top["event_id"], ev["event_id"])
        self.assertIn("snapshot_url", top)
        # 通知钩子被调用（用于邮件/短信渠道）
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["event_id"], ev["event_id"])
        # JSONL 落盘
        self.assertTrue(self.log_path.exists())
        self.assertIn(ev["event_id"], self.log_path.read_text(encoding="utf-8"))

    def test_03_cooldown_skips_repeat_from_same_source(self):
        before = self._events_count()
        with mock.patch.object(notify, "notify_alarm"):
            first = self._post(_payload(self.b64, cooldown=60), ip="10.9.9.3")
            second = self._post(_payload(self.b64, cooldown=60), ip="10.9.9.3")
        self.assertEqual(first.status_code, 200)
        self.assertTrue(first.get_json()["data"]["recorded"])
        self.assertEqual(second.status_code, 200)
        j = second.get_json()
        self.assertTrue(j["success"])
        self.assertFalse(j["data"]["recorded"])
        self.assertTrue(j["data"]["skipped"])
        self.assertEqual(j["data"]["reason"], "cooldown")
        self.assertGreater(j["data"]["retry_after"], 0)
        self.assertIn("冷却", j["message"])
        self.assertEqual(self._events_count(), before + 1, "冷却期内不应重复记录")

    def test_04_different_sources_not_blocked(self):
        with mock.patch.object(notify, "notify_alarm"):
            a = self._post(_payload(self.b64, cooldown=60), ip="10.9.9.4")
            b = self._post(_payload(self.b64, cooldown=60), ip="10.9.9.5")
        self.assertTrue(a.get_json()["data"]["recorded"])
        self.assertTrue(b.get_json()["data"]["recorded"], "不同来源（不同 IP）应各自独立记录")
        self.assertNotEqual(a.get_json()["data"]["event"]["event_id"], b.get_json()["data"]["event"]["event_id"])

    def test_05_invalid_payloads(self):
        # 缺少 image
        resp = self._post({"count": 1, "max_confidence": 0.5}, ip="10.9.9.6")
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["error"]["code"], "MISSING_IMAGE")
        # 非法 base64 / 非图片内容
        resp = self._post(_payload("not-an-image!!!"), ip="10.9.9.6")
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["error"]["code"], "INVALID_IMAGE")
        # 非 JSON 请求体
        resp = self.client.post("/api/camera/client-alarm", data="x", content_type="text/plain")
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["error"]["code"], "INVALID_PARAMETER")
        # 字段越界
        cases = [
            {"count": -1},
            {"count": 1001},
            {"count": "abc"},
            {"max_confidence": 0.0},
            {"max_confidence": 1.5},
            {"alarm_frames": 0},
            {"alarm_frames": 61},
            {"cooldown": -1},
            {"cooldown": 4000},
            {"conf": 1.2},
            {"imgsz": 100},
            {"imgsz": 9999},
            {"infer_ms": -5},
        ]
        for over in cases:
            with self.subTest(over=over):
                resp = self._post(_payload(self.b64, **over), ip="10.9.9.7")
                self.assertEqual(resp.status_code, 400, f"{over} 应返回 400")
                self.assertEqual(resp.get_json()["error"]["code"], "INVALID_PARAMETER")

    def test_06_invalid_image_does_not_consume_cooldown(self):
        ip = "10.9.9.8"
        bad = self._post(_payload("!!!!"), ip=ip)
        self.assertEqual(bad.status_code, 400)
        with mock.patch.object(notify, "notify_alarm"):
            good = self._post(_payload(self.b64, cooldown=60), ip=ip)
        self.assertEqual(good.status_code, 200)
        self.assertTrue(good.get_json()["data"]["recorded"], "无效图片不应占用冷却名额")


class ClientCameraFrontendTestCase(unittest.TestCase):
    """WebUI「我的摄像头」面板 HTML / JS 关键标记。"""

    def test_01_panel_html_markers(self):
        html = webui._client_camera_html()
        for marker in ('id="cc-card"', 'id="cc-start"', 'id="cc-stop"', 'id="cc-canvas"', 'id="cc-video"',
                       'id="cc-photo"', 'id="cc-photo-btn"', 'id="cc-frames"', 'id="cc-streak"',
                       'id="cc-alarms"', 'id="cc-alert"', 'id="cc-msg"', 'id="cc-tip"'):
            self.assertIn(marker, html, f"缺少 {marker}")
        self.assertIn("我的摄像头", html)
        self.assertIn("开启我的摄像头", html)
        self.assertIn("手机拍照检测", html)
        self.assertNotIn("__DEF_CONF__", html)
        self.assertNotIn("__API_PORT_SHOWN__", html)

    def test_02_panel_js_markers(self):
        js = webui._client_camera_js()
        self.assertIn("getUserMedia", js)
        self.assertIn("/api/detect", js)
        self.assertIn("/api/camera/client-alarm", js)
        self.assertIn("window.__ccCleanup", js)
        self.assertIn(f":' + {API_PORT};", js)
        self.assertNotIn("__API_PORT__", js)

    def test_03_build_demo_registers_panel(self):
        src = (PROJECT_ROOT / "webui.py").read_text(encoding="utf-8")
        self.assertIn("value=_client_camera_html()", src)
        self.assertIn("js_on_load=_client_camera_js()", src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
