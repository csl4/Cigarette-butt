# -*- coding: utf-8 -*-
"""报警通知模块：摄像头触发烟头报警后，自动发送邮件和/或短信。

配置方式（优先级从高到低）：
1. 环境变量（便于部署时注入，见下方 _apply_env）
2. 项目根目录 ``notify_config.json``（可从 ``notify_config.example.json`` 复制修改）
3. 内置默认值（渠道默认关闭，不会误发）

支持渠道：
- 邮件：标准 SMTP（SSL / STARTTLS / 明文），HTML 正文 + 报警抓拍图作为附件
- 短信：``aliyun``（阿里云短信 SendSms，RPC 签名）、``twilio``（Twilio Messages API）、
  ``webhook``（通用 HTTP POST，可接任意短信网关 / 企业微信 / 钉钉 / 自建服务）

设计要点：
- 不阻塞摄像头线程：``notify_alarm()`` 只做节流判断并入队，由后台线程实际发送
- 节流：``cooldown`` 秒内不重复通知；检出数量小于 ``min_count`` 不通知
- 演练模式：``dry_run=true`` 时不真正发信，把邮件/短信内容写成预览文件到
  ``outputs/notifications/preview/``，方便本地验证
- 全程留痕：每次发送结果追加到 ``outputs/notifications/history.jsonl``，并保留最近 50 条供接口/界面查看
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import html
import json
import queue
import smtplib
import threading
import time
import uuid
from collections import deque
from copy import deepcopy
from datetime import datetime
from email.message import EmailMessage
from email.utils import formatdate
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests

from config import NOTIFY_CONFIG_FILE, OUTPUT_DIR

NOTIFY_DIR = Path(OUTPUT_DIR) / "notifications"
HISTORY_FILE = NOTIFY_DIR / "history.jsonl"
PREVIEW_DIR = NOTIFY_DIR / "preview"

CHANNEL_LABELS = {"email": "邮件", "sms": "短信"}
ALL_CHANNELS = ("email", "sms")
_SENTINEL = object()

DEFAULT_CONFIG: dict[str, Any] = {
    "enabled": True,
    "dry_run": False,
    "cooldown": 60,          # 两条通知之间的最短间隔（秒），避免短信/邮件轰炸
    "min_count": 1,          # 画面检出烟头数达到该值才通知
    "email": {
        "enabled": False,
        "smtp_host": "smtp.qq.com",
        "smtp_port": 465,
        "security": "ssl",   # ssl / starttls / none
        "username": "",
        "password": "",
        "from": "",
        "to": [],
        "subject_prefix": "[烟头检测报警]",
        "timeout": 10,
    },
    "sms": {
        "enabled": False,
        "provider": "aliyun",  # aliyun / twilio / webhook
        "to": [],
        "aliyun": {
            "access_key_id": "",
            "access_key_secret": "",
            "sign_name": "",
            "template_code": "",
            "region_id": "cn-hangzhou",
            "template_param": {"count": "{count}"},
            "endpoint": "https://dysmsapi.aliyuncs.com/",
        },
        "twilio": {
            "account_sid": "",
            "auth_token": "",
            "from": "",
        },
        "webhook": {
            "url": "",
            "token": "",
            "timeout": 10,
        },
    },
}


# ---------------------------------------------------------------------------
# 配置加载
# ---------------------------------------------------------------------------
def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on", "y"}


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        items = list(value)
    else:
        items = str(value).replace("，", ",").replace(";", ",").replace("；", ",").split(",")
    return [str(x).strip() for x in items if str(x).strip()]


def _as_int(value: Any, default: int) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _deep_merge(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def _apply_env(cfg: dict) -> dict:
    """环境变量覆盖配置文件（部署时无需改文件）。"""
    import os

    def _set(path: tuple[str, ...], raw: Any, cast=None) -> None:
        node = cfg
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = cast(raw) if cast else raw

    e = lambda name: os.getenv(name)  # noqa: E731

    if e("NOTIFY_ENABLED") is not None:
        cfg["enabled"] = _as_bool(e("NOTIFY_ENABLED"), True)
    if e("NOTIFY_DRY_RUN") is not None:
        cfg["dry_run"] = _as_bool(e("NOTIFY_DRY_RUN"), False)
    if e("NOTIFY_COOLDOWN") is not None:
        cfg["cooldown"] = _as_float(e("NOTIFY_COOLDOWN"), 60)
    if e("NOTIFY_MIN_COUNT") is not None:
        cfg["min_count"] = _as_int(e("NOTIFY_MIN_COUNT"), 1)

    if e("NOTIFY_EMAIL_ENABLED") is not None:
        _set(("email", "enabled"), _as_bool(e("NOTIFY_EMAIL_ENABLED"), False))
    for env_name, key in (
        ("SMTP_HOST", "smtp_host"),
        ("NOTIFY_SMTP_HOST", "smtp_host"),
        ("SMTP_SECURITY", "security"),
        ("SMTP_USER", "username"),
        ("NOTIFY_SMTP_USER", "username"),
        ("SMTP_PASSWORD", "password"),
        ("SMTP_FROM", "from"),
        ("EMAIL_SUBJECT_PREFIX", "subject_prefix"),
    ):
        if e(env_name):
            _set(("email", key), e(env_name))
    if e("SMTP_PORT"):
        _set(("email", "smtp_port"), _as_int(e("SMTP_PORT"), 465))
    for env_name in ("MAIL_TO", "NOTIFY_EMAIL_TO", "EMAIL_TO"):
        if e(env_name):
            _set(("email", "to"), _as_list(e(env_name)))

    if e("NOTIFY_SMS_ENABLED") is not None:
        _set(("sms", "enabled"), _as_bool(e("NOTIFY_SMS_ENABLED"), False))
    elif e("SMS_ENABLED") is not None:
        _set(("sms", "enabled"), _as_bool(e("SMS_ENABLED"), False))
    if e("SMS_PROVIDER"):
        _set(("sms", "provider"), e("SMS_PROVIDER").strip().lower())
    for env_name in ("SMS_TO", "NOTIFY_SMS_TO"):
        if e(env_name):
            _set(("sms", "to"), _as_list(e(env_name)))
    for env_name, key in (
        ("SMS_ACCESS_KEY_ID", "access_key_id"),
        ("SMS_ACCESS_KEY_SECRET", "access_key_secret"),
        ("SMS_SIGN_NAME", "sign_name"),
        ("SMS_TEMPLATE_CODE", "template_code"),
        ("SMS_REGION_ID", "region_id"),
    ):
        if e(env_name):
            _set(("sms", "aliyun", key), e(env_name))
    if e("SMS_TEMPLATE_PARAM"):
        try:
            tp = json.loads(e("SMS_TEMPLATE_PARAM"))
            if isinstance(tp, dict):
                cfg["sms"]["aliyun"]["template_param"] = tp
        except Exception:
            pass
    for env_name, key in (
        ("TWILIO_ACCOUNT_SID", "account_sid"),
        ("TWILIO_AUTH_TOKEN", "auth_token"),
        ("TWILIO_FROM", "from"),
    ):
        if e(env_name):
            _set(("sms", "twilio", key), e(env_name))
    if e("SMS_WEBHOOK_URL"):
        _set(("sms", "webhook", "url"), e("SMS_WEBHOOK_URL"))
    if e("SMS_WEBHOOK_TOKEN"):
        _set(("sms", "webhook", "token"), e("SMS_WEBHOOK_TOKEN"))
    return cfg


def _normalize(cfg: dict) -> dict:
    """把配置文件里的松散类型收敛为预期类型。"""
    cfg["enabled"] = _as_bool(cfg.get("enabled"), True)
    cfg["dry_run"] = _as_bool(cfg.get("dry_run"), False)
    cfg["cooldown"] = max(0.0, _as_float(cfg.get("cooldown"), 60.0))
    cfg["min_count"] = max(0, _as_int(cfg.get("min_count"), 1))

    email = cfg.setdefault("email", {})
    email["enabled"] = _as_bool(email.get("enabled"), False)
    email["smtp_host"] = str(email.get("smtp_host") or "").strip()
    email["smtp_port"] = _as_int(email.get("smtp_port"), 465)
    email["security"] = str(email.get("security") or "ssl").strip().lower()
    if email["security"] not in ("ssl", "starttls", "none"):
        email["security"] = "ssl"
    email["username"] = str(email.get("username") or "").strip()
    email["password"] = str(email.get("password") or "")
    email["from"] = str(email.get("from") or "").strip()
    email["to"] = _as_list(email.get("to"))
    email["subject_prefix"] = str(email.get("subject_prefix") or "[烟头检测报警]").strip()
    email["timeout"] = max(1.0, _as_float(email.get("timeout"), 10.0))

    sms = cfg.setdefault("sms", {})
    sms["enabled"] = _as_bool(sms.get("enabled"), False)
    sms["provider"] = str(sms.get("provider") or "aliyun").strip().lower()
    sms["to"] = _as_list(sms.get("to"))
    aliyun = sms.setdefault("aliyun", {})
    for key in ("access_key_id", "access_key_secret", "sign_name", "template_code"):
        aliyun[key] = str(aliyun.get(key) or "").strip()
    aliyun["region_id"] = str(aliyun.get("region_id") or "cn-hangzhou").strip()
    if not isinstance(aliyun.get("template_param"), dict):
        aliyun["template_param"] = {"count": "{count}"}
    aliyun["endpoint"] = str(aliyun.get("endpoint") or "https://dysmsapi.aliyuncs.com/").strip()
    twilio = sms.setdefault("twilio", {})
    for key in ("account_sid", "auth_token", "from"):
        twilio[key] = str(twilio.get(key) or "").strip()
    webhook = sms.setdefault("webhook", {})
    webhook["url"] = str(webhook.get("url") or "").strip()
    webhook["token"] = str(webhook.get("token") or "").strip()
    webhook["timeout"] = max(1.0, _as_float(webhook.get("timeout"), 10.0))
    return cfg


def load_config(config_path: str | Path | None = None) -> tuple[dict[str, Any], Path]:
    """读取 notify_config.json 并叠加环境变量，返回 (配置, 配置文件路径)。"""
    path = Path(config_path) if config_path else Path(NOTIFY_CONFIG_FILE)
    cfg = deepcopy(DEFAULT_CONFIG)
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                _deep_merge(cfg, raw)
        except Exception:
            # 配置文件写坏时退回默认配置（渠道关闭），不阻断服务启动
            cfg = deepcopy(DEFAULT_CONFIG)
    cfg = _apply_env(cfg)
    return _normalize(cfg), path


# ---------------------------------------------------------------------------
# 渠道就绪判断
# ---------------------------------------------------------------------------
def _email_ready(cfg: dict) -> tuple[bool, str]:
    e = cfg["email"]
    if not e.get("enabled"):
        return False, "未启用"
    missing = []
    if not e.get("smtp_host"):
        missing.append("smtp_host")
    if not (e.get("from") or e.get("username")):
        missing.append("from/username")
    if not e.get("to"):
        missing.append("to（收件人）")
    if missing:
        return False, "缺少 " + " / ".join(missing)
    return True, f"SMTP {e['smtp_host']}:{e['smtp_port']} → {len(e['to'])} 个收件人"


def _sms_ready(cfg: dict) -> tuple[bool, str]:
    s = cfg["sms"]
    if not s.get("enabled"):
        return False, "未启用"
    provider = s.get("provider")
    if provider == "aliyun":
        a = s["aliyun"]
        missing = [k for k in ("access_key_id", "access_key_secret", "sign_name", "template_code") if not a.get(k)]
        if not s.get("to"):
            missing.append("to（手机号）")
        if missing:
            return False, "缺少 " + " / ".join(missing)
        return True, f"阿里云短信 → {len(s['to'])} 个号码"
    if provider == "twilio":
        t = s["twilio"]
        missing = [k for k in ("account_sid", "auth_token", "from") if not t.get(k)]
        if not s.get("to"):
            missing.append("to（手机号）")
        if missing:
            return False, "缺少 Twilio " + " / ".join(missing)
        return True, f"Twilio 短信 → {len(s['to'])} 个号码"
    if provider == "webhook":
        w = s["webhook"]
        if not w.get("url"):
            return False, "缺少 webhook.url"
        return True, "Webhook 短信网关"
    return False, f"不支持的短信服务商: {provider}"


def channel_details(cfg: dict) -> list[dict[str, Any]]:
    """返回两个渠道的配置状态（不包含任何密码/密钥）。"""
    email_ok, email_detail = _email_ready(cfg)
    sms_ok, sms_detail = _sms_ready(cfg)
    dry = bool(cfg.get("dry_run"))
    return [
        {
            "name": "email",
            "label": "邮件",
            "provider": "smtp",
            "enabled": bool(cfg["email"].get("enabled")),
            "ready": email_ok,
            "active": bool(email_ok or (dry and cfg["email"].get("enabled"))),
            "detail": email_detail,
            "targets": [_mask_target(x, "email") for x in cfg["email"].get("to", [])],
        },
        {
            "name": "sms",
            "label": "短信",
            "provider": cfg["sms"].get("provider", ""),
            "enabled": bool(cfg["sms"].get("enabled")),
            "ready": sms_ok,
            "active": bool(sms_ok or (dry and cfg["sms"].get("enabled"))),
            "detail": sms_detail,
            "targets": [_mask_target(x, "sms") for x in cfg["sms"].get("to", [])],
        },
    ]


def active_channels(cfg: dict) -> list[str]:
    return [item["name"] for item in channel_details(cfg) if item["active"]]


def _mask_target(target: str, kind: str) -> str:
    target = str(target)
    if kind == "email" and "@" in target:
        name, domain = target.split("@", 1)
        return f"{name[:1]}***@{domain}"
    if kind == "sms" and len(target) >= 7:
        return f"{target[:3]}****{target[-4:]}"
    return target


# ---------------------------------------------------------------------------
# 消息构造
# ---------------------------------------------------------------------------
def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _fmt_time(value: Any) -> str:
    text = str(value or "").replace("T", " ")
    return text[:19] if text else datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def format_short_text(event: dict) -> str:
    """短信正文（简短中文，控制长度）。"""
    ts = _fmt_time(event.get("timestamp"))
    source = str(event.get("source") or "未知视频源")
    count = int(event.get("count") or 0)
    conf = float(event.get("max_confidence") or 0.0)
    frames = int(event.get("alarm_frames") or 0)
    return (
        f"【烟头检测报警】{ts} 视频源 {source} 检出 {count} 个烟头"
        f"（最高置信度 {conf:.2f}），已连续 {frames} 帧命中，请及时清理并核查。"
    )


def format_email_subject(event: dict, prefix: str = "[烟头检测报警]") -> str:
    ts = _fmt_time(event.get("timestamp"))
    return (
        f"{prefix} {ts} · 检出 {int(event.get('count') or 0)} 个烟头 · "
        f"{str(event.get('source') or '未知视频源')}"
    )


def build_email_message(event: dict, cfg: dict) -> EmailMessage:
    """构造邮件（HTML 正文 + 抓拍附件）。"""
    ecfg = cfg["email"]
    sender = ecfg.get("from") or ecfg.get("username") or "noreply@localhost"
    recipients = list(ecfg.get("to") or [])
    subject = format_email_subject(event, ecfg.get("subject_prefix") or "[烟头检测报警]")

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = ", ".join(recipients) if recipients else "未配置收件人"
    msg["Date"] = formatdate(localtime=True)
    msg["X-Event-Id"] = str(event.get("event_id") or "")

    ts = _fmt_time(event.get("timestamp"))
    source = str(event.get("source") or "未知视频源")
    count = int(event.get("count") or 0)
    conf = float(event.get("max_confidence") or 0.0)
    frames = int(event.get("alarm_frames") or 0)
    event_id = str(event.get("event_id") or "")
    snapshot_name = Path(str(event.get("snapshot") or "")).name or "（无抓拍图）"
    message = str(event.get("message") or "连续多帧检测到烟头，触发报警，请及时清理并核查吸烟行为")

    text_body = "\n".join(
        [
            "烟头智能检测系统 · 报警通知",
            "----------------------------------------",
            f"报警时间：{ts}",
            f"视频源：{source}",
            f"检出数量：{count} 个烟头",
            f"最高置信度：{conf:.2f}",
            f"连续命中：{frames} 帧",
            f"事件编号：{event_id}",
            f"抓拍文件：{snapshot_name}",
            "----------------------------------------",
            message,
        ]
    )
    msg.set_content(text_body)

    rows = [
        ("报警时间", ts),
        ("视频源", source),
        ("检出数量", f"{count} 个烟头"),
        ("最高置信度", f"{conf:.2f}"),
        ("连续命中", f"{frames} 帧"),
        ("事件编号", event_id),
        ("抓拍文件", snapshot_name),
    ]
    rows_html = "".join(
        f'<tr><td style="padding:8px 12px;color:#667085;border-bottom:1px solid #ece6dc;">{html.escape(k)}</td>'
        f'<td style="padding:8px 12px;font-weight:700;color:#16202c;border-bottom:1px solid #ece6dc;">{html.escape(v)}</td></tr>'
        for k, v in rows
    )
    html_body = f"""\
<div style="font-family:'Microsoft YaHei','PingFang SC',sans-serif;max-width:560px;margin:0 auto;color:#16202c;">
  <div style="padding:16px 20px;background:#16202c;color:#fff;border-radius:12px 12px 0 0;">
    <div style="font-size:12px;letter-spacing:1px;color:#f3c8c2;">CIGARETTE BUTT DETECTION · ALARM</div>
    <div style="margin-top:6px;font-size:20px;font-weight:800;">检测到烟头 · 实时报警通知</div>
  </div>
  <div style="padding:18px 20px;background:#fffdf9;border:1px solid #ece6dc;border-top:none;">
    <p style="margin:0 0 12px;font-size:14px;line-height:1.7;color:#344054;">{html.escape(message)}</p>
    <table style="width:100%;border-collapse:collapse;font-size:13px;">{rows_html}</table>
    <div style="margin-top:14px;padding:10px 12px;border-radius:10px;background:#fff3f1;border:1px solid #f3c8c2;color:#b91c1c;font-size:13px;line-height:1.6;">
      报警抓拍图已作为附件随本邮件发送，同时保存在服务器 outputs/camera_events/{html.escape(snapshot_name)}。
    </div>
    <p style="margin:12px 0 0;font-size:12px;color:#8b8173;">本邮件由烟头智能检测系统自动发送，请勿直接回复。</p>
  </div>
</div>"""
    msg.add_alternative(html_body, subtype="html")

    snap_file = event.get("snapshot_file")
    if snap_file:
        p = Path(str(snap_file))
        if p.is_file():
            try:
                msg.add_attachment(
                    p.read_bytes(), maintype="image", subtype="jpeg", filename=p.name
                )
            except Exception:
                pass
    return msg


def _format_template_param(tp: dict, event: dict) -> dict[str, str]:
    values = {
        "count": str(int(event.get("count") or 0)),
        "source": str(event.get("source") or ""),
        "confidence": f"{float(event.get('max_confidence') or 0):.2f}",
        "time": _fmt_time(event.get("timestamp")),
        "frames": str(int(event.get("alarm_frames") or 0)),
        "event_id": str(event.get("event_id") or ""),
    }
    out: dict[str, str] = {}
    for key, raw in (tp or {}).items():
        text = str(raw)
        for k, v in values.items():
            text = text.replace("{" + k + "}", v)
        out[str(key)] = text[:100]
    return out


# ---------------------------------------------------------------------------
# 各渠道发送实现
# ---------------------------------------------------------------------------
def _now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _write_preview(preview_dir: Path | None, channel: str, event: dict, content: bytes | str, suffix: str) -> Path:
    base = Path(preview_dir) if preview_dir else PREVIEW_DIR
    base.mkdir(parents=True, exist_ok=True)
    eid = str(event.get("event_id") or "event").replace("/", "_")
    safe = "".join(ch for ch in eid if ch.isalnum() or ch in "-_")[:24] or "event"
    path = base / f"{channel}_{_now_stamp()}_{safe}{suffix}"
    if isinstance(content, str):
        content = content.encode("utf-8")
    path.write_bytes(content)
    return path


def _result(channel: str, provider: str, target: str, status: str, detail: str,
            event: dict, **extra: Any) -> dict[str, Any]:
    item = {
        "channel": channel,
        "channel_label": CHANNEL_LABELS.get(channel, channel),
        "provider": provider,
        "target": target,
        "status": status,  # sent / failed / simulated
        "detail": detail,
        "event_id": str(event.get("event_id") or ""),
        "event_time": _fmt_time(event.get("timestamp")),
        "time": _now_iso(),
    }
    item.update(extra)
    return item


def _send_email(cfg: dict, event: dict, dry_run: bool, preview_dir: Path | None) -> list[dict]:
    ecfg = cfg["email"]
    targets = list(ecfg.get("to") or [])
    target_label = ", ".join(targets) if targets else "(未配置收件人)"
    try:
        msg = build_email_message(event, cfg)
        if dry_run:
            path = _write_preview(preview_dir, "email", event, msg.as_bytes(), ".eml")
            return [
                _result("email", "smtp", target_label, "simulated",
                        f"演练模式：已生成邮件预览 {path.name}", event, preview=str(path))
            ]
        host = ecfg["smtp_host"]
        port = int(ecfg.get("smtp_port") or 465)
        security = ecfg.get("security") or "ssl"
        timeout = float(ecfg.get("timeout") or 10)
        if security == "ssl":
            client: smtplib.SMTP = smtplib.SMTP_SSL(host, port, timeout=timeout)
        else:
            client = smtplib.SMTP(host, port, timeout=timeout)
        try:
            if security == "starttls":
                client.starttls()
            if ecfg.get("username"):
                client.login(str(ecfg["username"]), str(ecfg.get("password") or ""))
            client.send_message(msg)
        finally:
            try:
                client.quit()
            except Exception:
                pass
        return [
            _result("email", "smtp", target_label, "sent",
                    f"已通过 {host}:{port} 发送（{len(targets)} 个收件人）", event)
        ]
    except Exception as exc:  # noqa: BLE001 任何异常都转为失败记录，不向外抛
        return [_result("email", "smtp", target_label, "failed", str(exc)[:300], event)]


def _percent_encode(value: Any) -> str:
    """阿里云 POP 签名要求的 percentEncode：UTF-8 + 仅保留 ~，*→%2A，空格→%20。"""
    return quote(str(value), safe="~")


def _aliyun_signature(params: dict[str, str], access_secret: str, method: str = "POST") -> str:
    canonical = "&".join(f"{_percent_encode(k)}={_percent_encode(v)}" for k, v in sorted(params.items()))
    string_to_sign = f"{method}&{_percent_encode('/')}&{_percent_encode(canonical)}"
    digest = hmac.new((access_secret + "&").encode("utf-8"), string_to_sign.encode("utf-8"), hashlib.sha1).digest()
    return base64.b64encode(digest).decode("ascii")


def _send_sms_aliyun(cfg: dict, event: dict, text: str, dry_run: bool, preview_dir: Path | None) -> list[dict]:
    scfg = cfg["sms"]
    acfg = scfg["aliyun"]
    targets = list(scfg.get("to") or [])
    target_label = ", ".join(targets) if targets else "(未配置号码)"
    try:
        params: dict[str, str] = {
            "AccessKeyId": acfg["access_key_id"],
            "Action": "SendSms",
            "Format": "JSON",
            "Version": "2017-05-25",
            "RegionId": acfg.get("region_id") or "cn-hangzhou",
            "PhoneNumbers": ",".join(targets),
            "SignName": acfg["sign_name"],
            "TemplateCode": acfg["template_code"],
            "TemplateParam": json.dumps(
                _format_template_param(acfg.get("template_param") or {"count": "{count}"}, event),
                ensure_ascii=False, separators=(",", ":"),
            ),
            "SignatureMethod": "HMAC-SHA1",
            "SignatureVersion": "1.0",
            "SignatureNonce": uuid.uuid4().hex,
            "Timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        if dry_run:
            safe_req = dict(params)
            safe_req["AccessKeyId"] = "***"
            payload = {"provider": "aliyun", "to": targets, "text": text, "template_param": params["TemplateParam"],
                       "request": safe_req, "signature": "(演练模式不计算)"}
            path = _write_preview(preview_dir, "sms_aliyun", event,
                                  json.dumps(payload, ensure_ascii=False, indent=2), ".json")
            return [
                _result("sms", "aliyun", target_label, "simulated",
                        f"演练模式：已生成短信预览 {path.name}", event, preview=str(path))
            ]
        params["Signature"] = _aliyun_signature(params, acfg["access_key_secret"])
        resp = requests.post(acfg.get("endpoint") or "https://dysmsapi.aliyuncs.com/", data=params, timeout=10)
        try:
            data = resp.json()
        except Exception:
            raise RuntimeError(f"阿里云响应不是 JSON（HTTP {resp.status_code}）")
        if data.get("Code") != "OK":
            raise RuntimeError(f"阿里云短信失败：{data.get('Code')} {data.get('Message')}")
        return [
            _result("sms", "aliyun", target_label, "sent",
                    f"阿里云短信已发送（BizId={data.get('BizId', '')}）", event)
        ]
    except Exception as exc:  # noqa: BLE001
        return [_result("sms", "aliyun", target_label, "failed", str(exc)[:300], event)]


def _send_sms_twilio(cfg: dict, event: dict, text: str, dry_run: bool, preview_dir: Path | None) -> list[dict]:
    scfg = cfg["sms"]
    tcfg = scfg["twilio"]
    targets = list(scfg.get("to") or [])
    target_label = ", ".join(targets) if targets else "(未配置号码)"
    try:
        if dry_run:
            payload = {"provider": "twilio", "from": tcfg.get("from", ""), "to": targets, "text": text,
                       "endpoint": f"https://api.twilio.com/2010-04-01/Accounts/***/Messages.json"}
            path = _write_preview(preview_dir, "sms_twilio", event,
                                  json.dumps(payload, ensure_ascii=False, indent=2), ".json")
            return [
                _result("sms", "twilio", target_label, "simulated",
                        f"演练模式：已生成短信预览 {path.name}", event, preview=str(path))
            ]
        url = f"https://api.twilio.com/2010-04-01/Accounts/{tcfg['account_sid']}/Messages.json"
        results: list[dict] = []
        for to in targets:
            try:
                resp = requests.post(
                    url,
                    auth=(tcfg["account_sid"], tcfg["auth_token"]),
                    data={"From": tcfg["from"], "To": to, "Body": text},
                    timeout=10,
                )
                if resp.status_code >= 400:
                    try:
                        err = resp.json()
                        detail = f"HTTP {resp.status_code}: {err.get('message') or err.get('code')}"
                    except Exception:
                        detail = f"HTTP {resp.status_code}: {resp.text[:120]}"
                    results.append(_result("sms", "twilio", _mask_target(to, "sms"), "failed", detail, event))
                    continue
                sid = ""
                try:
                    sid = str(resp.json().get("sid") or "")
                except Exception:
                    pass
                results.append(
                    _result("sms", "twilio", _mask_target(to, "sms"), "sent",
                            f"Twilio 已提交（SID={sid}）", event)
                )
            except Exception as exc:  # noqa: BLE001
                results.append(_result("sms", "twilio", _mask_target(to, "sms"), "failed", str(exc)[:300], event))
        return results or [_result("sms", "twilio", target_label, "failed", "未配置短信接收号码", event)]
    except Exception as exc:  # noqa: BLE001
        return [_result("sms", "twilio", target_label, "failed", str(exc)[:300], event)]


def _send_sms_webhook(cfg: dict, event: dict, text: str, dry_run: bool, preview_dir: Path | None) -> list[dict]:
    scfg = cfg["sms"]
    wcfg = scfg["webhook"]
    targets = list(scfg.get("to") or [])
    url = wcfg.get("url") or ""
    target_label = ", ".join(targets) if targets else url
    payload = {"text": text, "to": targets, "event": event}
    try:
        if dry_run:
            preview_payload = {"provider": "webhook", "url": url, "token": "***" if wcfg.get("token") else "",
                               "payload": payload}
            path = _write_preview(preview_dir, "sms_webhook", event,
                                  json.dumps(preview_payload, ensure_ascii=False, indent=2), ".json")
            return [
                _result("sms", "webhook", target_label or "(未配置 URL)", "simulated",
                        f"演练模式：已生成 Webhook 预览 {path.name}", event, preview=str(path))
            ]
        headers = {"Content-Type": "application/json"}
        if wcfg.get("token"):
            headers["Authorization"] = f"Bearer {wcfg['token']}"
        resp = requests.post(url, json=payload, headers=headers, timeout=float(wcfg.get("timeout") or 10))
        if resp.status_code >= 400:
            raise RuntimeError(f"Webhook 返回 HTTP {resp.status_code}: {resp.text[:160]}")
        return [
            _result("sms", "webhook", target_label, "sent", f"Webhook 已推送（HTTP {resp.status_code}）", event)
        ]
    except Exception as exc:  # noqa: BLE001
        return [_result("sms", "webhook", target_label or "(未配置 URL)", "failed", str(exc)[:300], event)]


def _send_sms(cfg: dict, event: dict, dry_run: bool, preview_dir: Path | None) -> list[dict]:
    scfg = cfg["sms"]
    provider = scfg.get("provider") or "aliyun"
    text = format_short_text(event)
    if provider == "aliyun":
        return _send_sms_aliyun(cfg, event, text, dry_run, preview_dir)
    if provider == "twilio":
        return _send_sms_twilio(cfg, event, text, dry_run, preview_dir)
    if provider == "webhook":
        return _send_sms_webhook(cfg, event, text, dry_run, preview_dir)
    return [_result("sms", provider, "-", "failed", f"不支持的短信服务商: {provider}", event)]


# ---------------------------------------------------------------------------
# 通知管理器
# ---------------------------------------------------------------------------
class NotificationManager:
    """负责节流、异步发送、结果记录与状态查询。线程安全。"""

    def __init__(
        self,
        config: dict | None = None,
        config_path: str | Path | None = None,
        history_file: str | Path | None = None,
        preview_dir: str | Path | None = None,
    ) -> None:
        self._lock = threading.RLock()
        if config is not None:
            merged = deepcopy(DEFAULT_CONFIG)
            _deep_merge(merged, config)
            self._cfg = _normalize(merged)
            self._config_path = Path(config_path) if config_path else Path(NOTIFY_CONFIG_FILE)
        else:
            self._cfg, self._config_path = load_config(config_path)
        self._config_file_existed = self._config_path.exists()
        self._history_file = Path(history_file) if history_file else HISTORY_FILE
        self._preview_dir = Path(preview_dir) if preview_dir else PREVIEW_DIR
        self._queue: queue.Queue = queue.Queue(maxsize=64)
        self._worker: threading.Thread | None = None
        self._idle = threading.Event()
        self._idle.set()
        self._stats: dict[str, int] = {"sent": 0, "failed": 0, "simulated": 0, "skipped": 0, "throttled": 0}
        self._recent: deque[dict] = deque(maxlen=50)
        self._last_notify_ts = 0.0

    # ------------------------------------------------------------------ 属性
    @property
    def config(self) -> dict:
        with self._lock:
            return deepcopy(self._cfg)

    def set_config(self, config: dict) -> dict:
        """运行中替换配置（主要供测试与调试使用）。"""
        merged = deepcopy(DEFAULT_CONFIG)
        _deep_merge(merged, config)
        with self._lock:
            self._cfg = _normalize(merged)
            return deepcopy(self._cfg)

    # ------------------------------------------------------------------ 状态
    def get_status(self) -> dict[str, Any]:
        with self._lock:
            cfg = self._cfg
            channels = channel_details(cfg)
            return {
                "success": True,
                "enabled": bool(cfg["enabled"]),
                "dry_run": bool(cfg["dry_run"]),
                "cooldown": cfg["cooldown"],
                "min_count": cfg["min_count"],
                "config_file": str(self._config_path),
                "config_file_exists": bool(self._config_file_existed),
                "preview_dir": str(self._preview_dir),
                "history_file": str(self._history_file),
                "channels": channels,
                "active_channels": [c["name"] for c in channels if c["active"]],
                "stats": dict(self._stats),
                "queue_size": self._queue.qsize(),
                "last": dict(self._recent[0]) if self._recent else None,
                "recent": [dict(x) for x in list(self._recent)[:10]],
            }

    def brief_text(self) -> str:
        """一行中文摘要，用于日志/测试输出。"""
        channels = channel_details(self._cfg)
        parts = []
        for ch in channels:
            state = "就绪" if ch["ready"] else ("演练" if ch["active"] else "未配置")
            parts.append(f"{ch['label']} {state}")
        return " · ".join(parts)

    # ------------------------------------------------------------------ 报警入口
    def notify_alarm(self, event: dict) -> dict[str, Any]:
        """摄像头报警回调入口：只做判断并入队，绝不阻塞调用线程。"""
        with self._lock:
            cfg = self._cfg
            if not cfg["enabled"]:
                self._stats["skipped"] += 1
                return {"queued": False, "reason": "disabled"}
            count = _as_int(event.get("count"), 0)
            if count < int(cfg["min_count"]):
                self._stats["skipped"] += 1
                return {"queued": False, "reason": "below_min_count", "min_count": cfg["min_count"]}
            channels = active_channels(cfg)
            if not channels:
                self._stats["skipped"] += 1
                return {"queued": False, "reason": "no_channel"}
            now = time.time()
            cooldown = float(cfg["cooldown"])
            if cooldown > 0 and (now - self._last_notify_ts) < cooldown:
                self._stats["throttled"] += 1
                return {
                    "queued": False,
                    "reason": "throttled",
                    "next_in": round(cooldown - (now - self._last_notify_ts), 1),
                }
            self._last_notify_ts = now
            self._ensure_worker()
            self._idle.clear()
            try:
                self._queue.put_nowait((list(channels), deepcopy(event)))
            except queue.Full:
                self._stats["skipped"] += 1
                self._idle.set()
                return {"queued": False, "reason": "queue_full"}
        return {"queued": True, "channels": channels}

    def send_test(self, channels: list[str] | None = None) -> dict[str, Any]:
        """立即发送一条测试通知（同步执行，返回逐渠道结果）。"""
        requested = list(channels) if channels else list(ALL_CHANNELS)
        with self._lock:
            cfg = self._cfg
            if not cfg["enabled"]:
                return {
                    "success": False, "reason": "disabled", "results": [], "channels": channel_details(cfg),
                    "message": "通知功能已关闭（notify_config.json 中 enabled=false 或 NOTIFY_ENABLED=0）",
                }
            details = channel_details(cfg)
            detail_map = {d["name"]: d for d in details}
            selectable = [name for name in requested if detail_map.get(name, {}).get("active")]
            if not selectable:
                any_enabled = any(detail_map.get(name, {}).get("enabled") for name in requested)
                if not any_enabled:
                    msg = (
                        "尚未配置邮件/短信通知渠道：请复制 notify_config.example.json 为 notify_config.json，"
                        "填写 SMTP 或短信参数并把对应渠道 enabled 设为 true，或设置环境变量后重启服务"
                    )
                    reason = "not_configured"
                else:
                    misses = "；".join(
                        f"{detail_map[name]['label']}：{detail_map[name]['detail']}"
                        for name in requested
                        if name in detail_map and not detail_map[name]["active"]
                    )
                    msg = f"通知渠道配置不完整：{misses}"
                    reason = "not_ready"
                return {"success": False, "reason": reason, "results": [], "channels": details, "message": msg}
            dry_run = bool(cfg["dry_run"])
            event = _make_test_event()
            results = self._dispatch(event, selectable, dry_run)
            self._record(results)
        ok = all(r["status"] in ("sent", "simulated") for r in results) and bool(results)
        parts = " / ".join(f"{r['channel_label']} {_status_label(r['status'])}" for r in results)
        if dry_run:
            message = f"演练模式：已生成预览文件（{parts}），未真正发送。预览目录：{self._preview_dir}"
        elif ok:
            message = f"测试通知已发送（{parts}）"
        else:
            message = f"测试通知部分或全部失败（{parts}），详见 results"
        return {
            "success": ok, "reason": None if ok else "failed", "results": results,
            "channels": channel_details(cfg), "message": message, "dry_run": dry_run,
        }

    # ------------------------------------------------------------------ 发送与记录
    def _dispatch(self, event: dict, channels: list[str], dry_run: bool) -> list[dict]:
        results: list[dict] = []
        for channel in channels:
            try:
                if channel == "email":
                    results.extend(_send_email(self._cfg, event, dry_run, self._preview_dir))
                elif channel == "sms":
                    results.extend(_send_sms(self._cfg, event, dry_run, self._preview_dir))
            except Exception as exc:  # noqa: BLE001 单渠道异常不影响其它渠道
                results.append(
                    _result(channel, "-", "-", "failed", f"渠道内部错误: {str(exc)[:240]}", event)
                )
        return results

    def _record(self, results: list[dict]) -> None:
        if not results:
            return
        with self._lock:
            for item in results:
                self._recent.appendleft(item)
                status = item.get("status", "failed")
                self._stats[status] = self._stats.get(status, 0) + 1
            try:
                self._history_file.parent.mkdir(parents=True, exist_ok=True)
                with self._history_file.open("a", encoding="utf-8") as fh:
                    for item in results:
                        fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            except Exception:
                pass

    def _ensure_worker(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            t = threading.Thread(target=self._worker_loop, name="notify-worker", daemon=True)
            self._worker = t
            t.start()

    def _worker_loop(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=0.4)
            except queue.Empty:
                with self._lock:
                    if self._queue.empty():
                        self._idle.set()
                continue
            if item is _SENTINEL:
                self._queue.task_done()
                break
            try:
                channels, event = item
                dry_run = bool(self._cfg.get("dry_run"))
                results = self._dispatch(event, channels, dry_run)
                self._record(results)
            except Exception:  # noqa: BLE001 后台线程不能因单条通知失败而退出
                pass
            finally:
                self._queue.task_done()

    # ------------------------------------------------------------------ 测试辅助
    def wait_idle(self, timeout: float = 10.0) -> bool:
        """等待队列中的通知全部处理完（测试与优雅退出用）。"""
        return self._idle.wait(timeout)

    def close(self, timeout: float = 3.0) -> None:
        """停止后台线程。"""
        t = self._worker
        if t is not None and t.is_alive():
            try:
                self._queue.put_nowait(_SENTINEL)
            except queue.Full:
                pass
            t.join(timeout=timeout)
        self._worker = None


def _status_label(status: str) -> str:
    return {"sent": "已发送", "failed": "失败", "simulated": "演练预览"}.get(str(status), str(status))


def _make_test_event() -> dict[str, Any]:
    return {
        "event_id": "test-" + uuid.uuid4().hex[:8],
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": "测试通知（示例视频源）",
        "source_type": "test",
        "count": 3,
        "max_confidence": 0.91,
        "alarm_frames": 3,
        "frame_index": 0,
        "inference_ms": 0.0,
        "message": "这是一条测试通知，用于验证邮件/短信报警渠道是否配置成功，请忽略。",
    }


# ---------------------------------------------------------------------------
# 全局单例与便捷函数
# ---------------------------------------------------------------------------
_notifier: NotificationManager | None = None
_notifier_lock = threading.Lock()


def get_notifier() -> NotificationManager:
    """线程安全的全局通知管理器（Flask / Gradio / 摄像头共用）。"""
    global _notifier
    if _notifier is None:
        with _notifier_lock:
            if _notifier is None:
                _notifier = NotificationManager()
    return _notifier


def notify_alarm(event: dict) -> dict[str, Any]:
    """报警事件通知入口（由 camera.py 在触发报警时调用）。"""
    return get_notifier().notify_alarm(event)


def send_test_notification(channels: list[str] | None = None) -> dict[str, Any]:
    return get_notifier().send_test(channels=channels)


def get_notify_status() -> dict[str, Any]:
    return get_notifier().get_status()


def reset_notifier(config: dict | None = None, **kwargs: Any) -> NotificationManager:
    """重建全局管理器（测试用）。"""
    global _notifier
    with _notifier_lock:
        if _notifier is not None:
            _notifier.close()
        _notifier = NotificationManager(config=config, **kwargs)
        return _notifier
