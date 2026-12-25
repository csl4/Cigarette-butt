# -*- coding: utf-8 -*-
"""报警通知模块与通知接口自动化测试（不依赖真实 SMTP / 短信账号）。

覆盖：
- 配置加载、渠道就绪判断、默认未配置时不外发
- 邮件构造（主题/正文/抓拍附件）与 SMTP 发送（伪造 SMTP 客户端）
- 阿里云短信签名与请求参数、Twilio/Webhook（本地 HTTP 服务）
- 演练模式（preview 文件）、异步队列、冷却节流、最小检出数、历史记录
- Flask 通知接口：/api/notify/status、/api/notify/test 及错误分支

运行：
    python -m unittest tests.test_notify -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import notify  # noqa: E402
from api import app  # noqa: E402
from notify import (  # noqa: E402
    NotificationManager,
    active_channels,
    build_email_message,
    channel_details,
    format_email_subject,
    format_short_text,
    load_config,
)


def _event(**overrides) -> dict:
    event = {
        "event_id": "evt-001",
        "timestamp": "2026-12-25T14:30:00+08:00",
        "source": "摄像头 0",
        "source_type": "webcam",
        "count": 3,
        "max_confidence": 0.8765,
        "alarm_frames": 3,
        "frame_index": 42,
        "inference_ms": 21.5,
        "message": "连续多帧检测到烟头，触发报警，请及时清理并核查吸烟行为",
    }
    event.update(overrides)
    return event


class _FakeSMTP:
    """记录调用的伪 SMTP 客户端（同时模拟 SMTP 与 SMTP_SSL）。"""

    instances: list["_FakeSMTP"] = []

    def __init__(self, host=None, port=None, timeout=None):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.logged_in = None
        self.started_tls = False
        self.sent = []
        self.quit_called = False
        self.raise_on_send = None
        _FakeSMTP.instances.append(self)

    def starttls(self):
        self.started_tls = True

    def login(self, user, password):
        self.logged_in = (user, password)

    def send_message(self, msg):
        if self.raise_on_send:
            raise self.raise_on_send
        self.sent.append(msg)

    def quit(self):
        self.quit_called = True


class _CaptureHandler(BaseHTTPRequestHandler):
    received: list[dict] = []

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            body = raw.decode("utf-8", "replace")
        self.received.append(
            {"path": self.path, "headers": dict(self.headers), "body": body}
        )
        payload = json.dumps({"ok": True}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):  # 静默日志
        pass


class _FakeResponse:
    def __init__(self, json_data=None, status_code=200, text=""):
        self._json = json_data or {}
        self.status_code = status_code
        self.text = text or json.dumps(self._json)

    def json(self):
        return self._json


def _make_manager(tmp: Path, cfg: dict) -> NotificationManager:
    return NotificationManager(
        config=cfg,
        config_path=tmp / "notify_config.json",
        history_file=tmp / "history.jsonl",
        preview_dir=tmp / "preview",
    )


class NotifyUnitTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        _FakeSMTP.instances.clear()

    # ------------------------------------------------------------------ 配置
    def test_01_load_config_and_default_channels_off(self):
        cfg, path = load_config(self.tmp / "not_exists.json")
        self.assertTrue(path.name.endswith(".json"))
        self.assertTrue(cfg["enabled"])
        self.assertFalse(cfg["dry_run"])
        self.assertEqual(cfg["cooldown"], 60.0)
        for item in channel_details(cfg):
            self.assertFalse(item["ready"])
            self.assertFalse(item["active"])
        self.assertEqual(active_channels(cfg), [])
        # 默认配置下报警不会入队、不会建历史文件
        mgr = _make_manager(self.tmp, cfg)
        res = mgr.notify_alarm(_event())
        self.assertFalse(res["queued"])
        self.assertEqual(res["reason"], "no_channel")
        self.assertFalse((self.tmp / "history.jsonl").exists())
        mgr.close()

    def test_02_env_override(self):
        cfg_file = self.tmp / "notify_config.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "enabled": True,
                    "cooldown": 15,
                    "email": {"enabled": True, "to": ["file@example.com"]},
                }
            ),
            encoding="utf-8",
        )
        env = {
            "SMTP_HOST": "smtp.qq.com",
            "SMTP_PORT": "465",
            "SMTP_USER": "bot@qq.com",
            "SMTP_PASSWORD": "auth-code",
            "SMTP_FROM": "bot@qq.com",
            "MAIL_TO": "a@example.com, b@example.com",
            "NOTIFY_COOLDOWN": "30",
            "NOTIFY_DRY_RUN": "1",
        }
        with mock.patch.dict("os.environ", env, clear=False):
            cfg, _ = load_config(cfg_file)
        self.assertEqual(cfg["cooldown"], 30.0)
        self.assertTrue(cfg["dry_run"])
        self.assertEqual(cfg["email"]["smtp_host"], "smtp.qq.com")
        self.assertEqual(cfg["email"]["to"], ["a@example.com", "b@example.com"])
        items = {c["name"]: c for c in channel_details(cfg)}
        self.assertTrue(items["email"]["ready"])
        self.assertTrue(items["email"]["active"])
        self.assertFalse(items["sms"]["active"])

    # ------------------------------------------------------------------ 文案/邮件
    def test_03_format_text_and_email_with_attachment(self):
        snap = self.tmp / "alarm_test.jpg"
        snap.write_bytes(b"\xff\xd8\xff\xd9FAKEJPEG")
        ev = _event(snapshot="camera_events/alarm_test.jpg", snapshot_file=str(snap))
        text = format_short_text(ev)
        self.assertIn("烟头检测报警", text)
        self.assertIn("摄像头 0", text)
        self.assertIn("3 个烟头", text)
        self.assertIn("0.88", text)
        self.assertLessEqual(len(text), 120)
        subject = format_email_subject(ev)
        self.assertIn("3 个烟头", subject)
        self.assertIn("摄像头 0", subject)

        cfg = {
            "email": {
                "enabled": True,
                "smtp_host": "smtp.example.com",
                "from": "bot@example.com",
                "to": ["a@example.com", "b@example.com"],
                "subject_prefix": "[测试前缀]",
            }
        }
        msg = build_email_message(ev, notify._normalize(notify._deep_merge(notify.deepcopy(notify.DEFAULT_CONFIG), cfg)))
        self.assertTrue(msg["Subject"].startswith("[测试前缀]"))
        self.assertEqual(msg["To"], "a@example.com, b@example.com")
        self.assertEqual(msg["X-Event-Id"], "evt-001")
        content_types = [p.get_content_type() for p in msg.walk()]
        self.assertIn("text/plain", content_types)
        self.assertIn("text/html", content_types)
        attachments = list(msg.iter_attachments())
        self.assertEqual(len(attachments), 1)
        self.assertEqual(attachments[0].get_content_type(), "image/jpeg")
        self.assertEqual(attachments[0].get_filename(), "alarm_test.jpg")
        self.assertEqual(attachments[0].get_payload(decode=True), b"\xff\xd8\xff\xd9FAKEJPEG")

    # ------------------------------------------------------------------ 邮件发送
    def test_04_email_smtp_ssl_send(self):
        cfg = {
            "email": {
                "enabled": True,
                "smtp_host": "smtp.example.com",
                "smtp_port": 465,
                "security": "ssl",
                "username": "bot@example.com",
                "password": "secret-pw",
                "from": "bot@example.com",
                "to": ["a@example.com", "b@example.com"],
            }
        }
        mgr = _make_manager(self.tmp, cfg)
        with mock.patch.object(notify.smtplib, "SMTP_SSL", _FakeSMTP):
            res = mgr.send_test(["email"])
        self.assertTrue(res["success"], res)
        item = res["results"][0]
        self.assertEqual(item["status"], "sent")
        self.assertEqual(item["channel"], "email")
        self.assertEqual(item["target"], "a@example.com, b@example.com")
        self.assertEqual(len(_FakeSMTP.instances), 1)
        smtp = _FakeSMTP.instances[0]
        self.assertEqual((smtp.host, smtp.port), ("smtp.example.com", 465))
        self.assertEqual(smtp.logged_in, ("bot@example.com", "secret-pw"))
        self.assertEqual(len(smtp.sent), 1)
        self.assertTrue(smtp.quit_called)
        msg = smtp.sent[0]
        self.assertIn("烟头检测报警", msg["Subject"])
        self.assertTrue(mgr.get_status()["last"]["status"] in ("sent", "simulated"))
        mgr.close()

    def test_05_email_starttls_and_failure_recorded(self):
        cfg = {
            "email": {
                "enabled": True,
                "smtp_host": "smtp.example.com",
                "smtp_port": 587,
                "security": "starttls",
                "username": "bot@example.com",
                "password": "bad",
                "from": "bot@example.com",
                "to": ["a@example.com"],
            }
        }
        mgr = _make_manager(self.tmp, cfg)

        class _TlsFake(_FakeSMTP):
            pass

        with mock.patch.object(notify.smtplib, "SMTP", _TlsFake):
            res = mgr.send_test(["email"])
        self.assertTrue(res["success"])
        self.assertTrue(_FakeSMTP.instances[0].started_tls)

        # 发送抛异常 → failed 记录，不向调用方抛出
        _FakeSMTP.instances.clear()
        with mock.patch.object(notify.smtplib, "SMTP", _TlsFake):
            with mock.patch.object(
                _FakeSMTP, "send_message", side_effect=RuntimeError("535 auth failed")
            ):
                res2 = mgr.send_test(["email"])
        self.assertFalse(res2["success"])
        self.assertEqual(res2["results"][0]["status"], "failed")
        self.assertIn("auth failed", res2["results"][0]["detail"])
        # 历史记录落盘
        lines = (self.tmp / "history.jsonl").read_text(encoding="utf-8").strip().splitlines()
        self.assertGreaterEqual(len(lines), 2)
        self.assertEqual(json.loads(lines[-1])["status"], "failed")
        mgr.close()

    # ------------------------------------------------------------------ 短信：阿里云
    def test_06_aliyun_signature_and_request(self):
        cfg = {
            "sms": {
                "enabled": True,
                "provider": "aliyun",
                "to": ["13800000000"],
                "aliyun": {
                    "access_key_id": "AKID",
                    "access_key_secret": "SECRET",
                    "sign_name": "烟头检测",
                    "template_code": "SMS_123456",
                    "template_param": {"count": "{count}", "source": "{source}"},
                },
            }
        }
        mgr = _make_manager(self.tmp, cfg)
        captured: list[dict] = []

        def fake_post(url, data=None, timeout=None, **kwargs):
            captured.append({"url": url, "data": dict(data or {}), "timeout": timeout})
            return _FakeResponse({"Code": "OK", "Message": "OK", "BizId": "biz-1"})

        with mock.patch.object(notify.requests, "post", side_effect=fake_post):
            res = mgr.send_test(["sms"])
        self.assertTrue(res["success"], res)
        self.assertEqual(res["results"][0]["status"], "sent")
        self.assertEqual(len(captured), 1)
        req = captured[0]
        self.assertEqual(req["url"], "https://dysmsapi.aliyuncs.com/")
        data = req["data"]
        self.assertEqual(data["Action"], "SendSms")
        self.assertEqual(data["PhoneNumbers"], "13800000000")
        self.assertEqual(data["SignName"], "烟头检测")
        self.assertEqual(data["TemplateCode"], "SMS_123456")
        self.assertIn("Signature", data)
        self.assertEqual(len(data["Signature"]), 28, "HMAC-SHA1 的 Base64 签名长度应为 28")
        tp = json.loads(data["TemplateParam"])
        self.assertEqual(tp["count"], "3")
        self.assertEqual(tp["source"], "测试通知（示例视频源）")

        # 签名算法确定性：同参数同密钥结果一致
        params = {k: v for k, v in data.items() if k != "Signature"}
        sig = notify._aliyun_signature(params, "SECRET")
        self.assertEqual(sig, data["Signature"])

        # 业务失败（非 OK）→ failed
        with mock.patch.object(
            notify.requests, "post",
            return_value=_FakeResponse({"Code": "isv.BUSINESS_LIMIT_CONTROL", "Message": "触发流控"}),
        ):
            res2 = mgr.send_test(["sms"])
        self.assertFalse(res2["success"])
        self.assertEqual(res2["results"][0]["status"], "failed")
        self.assertIn("isv.BUSINESS_LIMIT_CONTROL", res2["results"][0]["detail"])
        mgr.close()

    # ------------------------------------------------------------------ 短信：Webhook / Twilio
    def test_07_webhook_sms_posts_json(self):
        _CaptureHandler.received = []
        server = HTTPServer(("127.0.0.1", 0), _CaptureHandler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        cfg = {
            "sms": {
                "enabled": True,
                "provider": "webhook",
                "to": ["13800000000"],
                "webhook": {"url": f"http://127.0.0.1:{port}/sms", "token": "abc-token", "timeout": 5},
            }
        }
        mgr = _make_manager(self.tmp, cfg)
        res = mgr.send_test(["sms"])
        self.assertTrue(res["success"], res)
        self.assertEqual(res["results"][0]["status"], "sent")
        self.assertEqual(len(_CaptureHandler.received), 1)
        rec = _CaptureHandler.received[0]
        self.assertEqual(rec["path"], "/sms")
        self.assertEqual(rec["headers"].get("Authorization"), "Bearer abc-token")
        self.assertIn("烟头检测报警", rec["body"]["text"])
        self.assertEqual(rec["body"]["to"], ["13800000000"])
        self.assertEqual(rec["body"]["event"]["count"], 3)
        mgr.close()

    def test_08_twilio_per_recipient(self):
        cfg = {
            "sms": {
                "enabled": True,
                "provider": "twilio",
                "to": ["+8613800000000", "+8613900000000"],
                "twilio": {"account_sid": "AC123", "auth_token": "tok", "from": "+15005550006"},
            }
        }
        mgr = _make_manager(self.tmp, cfg)
        calls = []

        def fake_post(url, auth=None, data=None, timeout=None, **kwargs):
            calls.append({"url": url, "auth": auth, "data": dict(data or {})})
            return _FakeResponse({"sid": "SM" + str(len(calls))}, status_code=201)

        with mock.patch.object(notify.requests, "post", side_effect=fake_post):
            res = mgr.send_test(["sms"])
        self.assertTrue(res["success"], res)
        self.assertEqual(len(res["results"]), 2)
        self.assertTrue(all(r["status"] == "sent" for r in res["results"]))
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["auth"], ("AC123", "tok"))
        self.assertIn("/Accounts/AC123/Messages.json", calls[0]["url"])
        self.assertEqual(calls[0]["data"]["To"], "+8613800000000")
        self.assertIn("烟头检测报警", calls[0]["data"]["Body"])
        # 结果里手机号脱敏
        self.assertNotIn("13800000000", json.dumps(res["results"], ensure_ascii=False))
        mgr.close()

    # ------------------------------------------------------------------ 演练模式 / 队列 / 节流
    def test_09_dry_run_preview_files(self):
        cfg = {
            "dry_run": True,
            "email": {"enabled": True, "smtp_host": "smtp.example.com", "to": ["a@example.com"]},
            "sms": {"enabled": True, "provider": "webhook", "to": ["13800000000"], "webhook": {"url": "http://sms.local/x"}},
        }
        mgr = _make_manager(self.tmp, cfg)
        res = mgr.send_test()
        self.assertTrue(res["success"], res)
        self.assertEqual(len(res["results"]), 2)
        self.assertTrue(all(r["status"] == "simulated" for r in res["results"]))
        self.assertIn("演练模式", res["message"])
        preview_files = sorted(p.name for p in (self.tmp / "preview").iterdir())
        self.assertEqual(len(preview_files), 2)
        self.assertTrue(any(name.endswith(".eml") for name in preview_files))
        self.assertTrue(any(name.endswith(".json") for name in preview_files))
        eml = next((self.tmp / "preview").glob("*.eml")).read_bytes()
        self.assertIn(b"Subject:", eml)
        self.assertIn(b"X-Event-Id:", eml)
        mgr.close()

    def test_10_alarm_queue_throttle_and_min_count(self):
        cfg = {
            "dry_run": True,
            "cooldown": 60,
            "min_count": 1,
            "email": {"enabled": True, "smtp_host": "smtp.example.com", "to": ["a@example.com"]},
        }
        mgr = _make_manager(self.tmp, cfg)
        first = mgr.notify_alarm(_event(event_id="evt-queued-1", count=2))
        self.assertTrue(first["queued"])
        self.assertEqual(first["channels"], ["email"])
        second = mgr.notify_alarm(_event(event_id="evt-queued-2", count=2))
        self.assertFalse(second["queued"])
        self.assertEqual(second["reason"], "throttled")
        self.assertTrue(mgr.wait_idle(8.0), "队列应在超时前处理完成")
        st = mgr.get_status()
        self.assertEqual(st["stats"]["simulated"], 1)
        self.assertEqual(st["stats"]["throttled"], 1)
        self.assertEqual(st["last"]["event_id"], "evt-queued-1")
        hist = (self.tmp / "history.jsonl").read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(hist), 1)
        self.assertEqual(json.loads(hist[0])["event_id"], "evt-queued-1")
        mgr.close()

        # min_count 过滤
        mgr2 = _make_manager(
            self.tmp,
            {
                "dry_run": True,
                "cooldown": 0,
                "min_count": 2,
                "email": {"enabled": True, "smtp_host": "smtp.example.com", "to": ["a@example.com"]},
            },
        )
        low = mgr2.notify_alarm(_event(count=1))
        self.assertFalse(low["queued"])
        self.assertEqual(low["reason"], "below_min_count")
        high = mgr2.notify_alarm(_event(count=2))
        self.assertTrue(high["queued"])
        mgr2.wait_idle(8.0)
        mgr2.close()

        # 总开关关闭
        mgr3 = _make_manager(
            self.tmp,
            {
                "enabled": False,
                "dry_run": True,
                "email": {"enabled": True, "smtp_host": "smtp.example.com", "to": ["a@example.com"]},
            },
        )
        off = mgr3.notify_alarm(_event())
        self.assertFalse(off["queued"])
        self.assertEqual(off["reason"], "disabled")
        res = mgr3.send_test()
        self.assertFalse(res["success"])
        self.assertEqual(res["reason"], "disabled")
        mgr3.close()


class NotifyApiTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self._patch = None

    def _use_manager(self, cfg: dict) -> NotificationManager:
        mgr = _make_manager(self.tmp, cfg)
        self.addCleanup(mgr.close)
        self._patch = mock.patch("api.get_notifier", return_value=mgr)
        self._patch.start()
        self.addCleanup(self._patch.stop)
        return mgr

    def test_01_routes_and_status(self):
        self._use_manager({"dry_run": True, "email": {"enabled": True, "smtp_host": "smtp.example.com", "to": ["a@example.com"]}})
        body = self.client.get("/").get_json()
        self.assertIn("GET /api/notify/status", body["endpoints"])
        self.assertIn("POST /api/notify/test", body["endpoints"])
        ex = self.client.get("/api/example").get_json()
        self.assertIn("notify_examples", ex)
        resp = self.client.get("/api/notify/status")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()["data"]
        self.assertTrue(data["success"] is True or data["enabled"] is True)
        names = [c["name"] for c in data["channels"]]
        self.assertEqual(names, ["email", "sms"])
        self.assertEqual(data["active_channels"], ["email"])
        # 不泄露任何密码/密钥字段
        raw = json.dumps(data, ensure_ascii=False)
        self.assertNotIn("password", raw)
        self.assertNotIn("access_key_secret", raw)

    def test_02_test_notify_success_dry_run(self):
        self._use_manager({"dry_run": True, "sms": {"enabled": True, "provider": "webhook", "webhook": {"url": "http://sms.local/x"}}})
        resp = self.client.post("/api/notify/test", json={"channels": ["sms"]})
        self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
        body = resp.get_json()
        self.assertTrue(body["success"])
        self.assertTrue(body["data"]["dry_run"])
        self.assertEqual(body["data"]["results"][0]["status"], "simulated")
        self.assertEqual(body["data"]["results"][0]["channel"], "sms")

    def test_03_not_configured_and_invalid_channels(self):
        mgr1 = _make_manager(self.tmp, {"email": {"enabled": False}, "sms": {"enabled": False}})
        self.addCleanup(mgr1.close)
        with mock.patch("api.get_notifier", return_value=mgr1):
            resp = self.client.post("/api/notify/test")
            self.assertEqual(resp.status_code, 400)
            self.assertEqual(resp.get_json()["error"]["code"], "NOTIFY_NOT_CONFIGURED")
            # 渠道启用但配置不完整 → 同样 400，并提示缺什么
            resp = self.client.post("/api/notify/test", json={"channels": ["fax"]})
            self.assertEqual(resp.status_code, 400)
            self.assertEqual(resp.get_json()["error"]["code"], "INVALID_PARAMETER")
        mgr2 = _make_manager(self.tmp, {"email": {"enabled": True, "smtp_host": "", "to": []}})
        self.addCleanup(mgr2.close)
        with mock.patch("api.get_notifier", return_value=mgr2):
            resp = self.client.post("/api/notify/test", json={"channels": ["email"]})
            self.assertEqual(resp.status_code, 400)
            self.assertEqual(resp.get_json()["error"]["code"], "NOTIFY_NOT_CONFIGURED")
            self.assertIn("smtp_host", resp.get_json()["error"]["message"])

    def test_04_disabled_master(self):
        self._use_manager({"enabled": False, "email": {"enabled": True, "smtp_host": "smtp.example.com", "to": ["a@example.com"]}})
        resp = self.client.post("/api/notify/test")
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["error"]["code"], "NOTIFY_DISABLED")


if __name__ == "__main__":
    unittest.main(verbosity=2)
