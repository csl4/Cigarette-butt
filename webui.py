# -*- coding: utf-8 -*-
"""Gradio WebUI：单图检测、批量检测、模型指标与 API 说明。"""
from __future__ import annotations

import html
import json
import time
import uuid
from datetime import datetime
from io import BytesIO
from pathlib import Path

import gradio as gr
import pandas as pd
from PIL import Image

from camera import (
    get_camera,
    placeholder_image,
    start_camera,
    stop_camera,
)
from config import (
    API_HOST,
    API_PORT,
    CAMERA_ALARM_COOLDOWN,
    CAMERA_ALARM_FRAMES,
    CAMERA_DEFAULT_SOURCE,
    CAMERA_DEMO_VIDEO,
    CAMERA_EVENT_DIR,
    CAMERA_IMGSZ,
    DEFAULT_CONF,
    DEFAULT_IOU,
    display_host,
    https_enabled,
    MODEL_INFO_FILE,
    OUTPUT_DIR,
    PROJECT_ROOT,
    SAMPLES_DIR,
    SSL_CERT_FILE,
    SSL_KEY_FILE,
    url_scheme,
    WEBUI_HOST,
    WEBUI_PORT,
)
from detector import get_detector, get_model_info
from notify import get_notifier

MAX_BATCH_UI = 24
SINGLE_HEADERS = ["序号", "类别", "中文名", "置信度", "x1", "y1", "x2", "y2"]
BATCH_HEADERS = ["文件名", "图片尺寸", "烟头数量", "最高置信度", "推理耗时(ms)", "检测结论"]
CAMERA_EVENT_HEADERS = ["报警时间", "烟头数", "最高置信度", "视频源", "抓拍文件"]

SAMPLE_FILES = [
    SAMPLES_DIR / "sample_01_lawn.jpg",
    SAMPLES_DIR / "sample_02_curb.jpg",
    SAMPLES_DIR / "sample_03_asphalt.jpg",
    SAMPLES_DIR / "sample_04_debris.jpg",
    SAMPLES_DIR / "sample_05_pavement.jpg",
    SAMPLES_DIR / "sample_06_corner.jpg",
]
SAMPLE_FILES = [p for p in SAMPLE_FILES if p.exists()]

CUSTOM_CSS = r"""
:root {
  --cb-ink: #16202c;
  --cb-muted: #667085;
  --cb-bg: #f3efe7;
  --cb-paper: #fffdf9;
  --cb-line: #e7dfd2;
  --cb-red: #e62e2e;
  --cb-red-dark: #b91c1c;
  --cb-green: #12805c;
}
body, .gradio-container {
  background: var(--cb-bg) !important;
  font-family: "Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC", "Noto Sans SC", "Segoe UI", sans-serif !important;
  color: var(--cb-ink);
}
.gradio-container {
  max-width: 1300px !important;
  margin: 0 auto !important;
  padding: 0 18px 26px !important;
}
footer { display: none !important; }

/* ---------- Hero ---------- */
#hero {
  position: relative;
  overflow: hidden;
  margin: 18px 0 18px;
  padding: 34px 38px 28px;
  border-radius: 24px;
  color: #fff;
  background:
    radial-gradient(760px 300px at 92% -30%, rgba(230, 46, 46, 0.52), transparent 62%),
    radial-gradient(540px 280px at 2% 120%, rgba(64, 130, 210, 0.28), transparent 65%),
    linear-gradient(135deg, #101822 0%, #182431 56%, #1d2b3c 100%);
  box-shadow: 0 22px 50px rgba(16, 24, 34, 0.24);
}
#hero::after {
  content: "";
  position: absolute;
  inset: 0;
  background-image:
    linear-gradient(rgba(255, 255, 255, 0.05) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255, 255, 255, 0.05) 1px, transparent 1px);
  background-size: 36px 36px;
  -webkit-mask-image: linear-gradient(to left, rgba(0, 0, 0, 0.95), transparent 72%);
  mask-image: linear-gradient(to left, rgba(0, 0, 0, 0.95), transparent 72%);
  pointer-events: none;
}
.hero-inner { position: relative; z-index: 1; }
.hero-top { display: flex; align-items: center; justify-content: space-between; gap: 14px; flex-wrap: wrap; }
.hero-eyebrow { display: flex; align-items: center; gap: 10px; font-size: 12px; font-weight: 700; letter-spacing: 2.4px; color: rgba(255, 255, 255, 0.72); text-transform: uppercase; }
.hero-dot { width: 8px; height: 8px; border-radius: 50%; background: #ff5a4f; box-shadow: 0 0 0 5px rgba(255, 90, 79, 0.18); }
.hero-tags { display: flex; gap: 8px; flex-wrap: wrap; }
.hero-tag { font-size: 12px; font-weight: 600; color: rgba(255, 255, 255, 0.88); padding: 5px 11px; border-radius: 999px; border: 1px solid rgba(255, 255, 255, 0.18); background: rgba(255, 255, 255, 0.07); }
#hero h1, #hero .hero-title {
  margin: 18px 0 8px !important;
  font-size: 44px !important;
  line-height: 1.16 !important;
  font-weight: 800 !important;
  letter-spacing: 1px !important;
  color: #ffffff !important;
  background: transparent !important;
  text-shadow: none !important;
}
#hero h1 em, #hero .hero-title em { font-style: normal !important; color: #ff7064 !important; }
.hero-sub { max-width: 760px; margin: 0; font-size: 15px; line-height: 1.75; color: rgba(255, 255, 255, 0.74); }
.hero-stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-top: 24px; }
.hero-stat { padding: 14px 16px 13px; border-radius: 14px; border: 1px solid rgba(255, 255, 255, 0.13); background: rgba(255, 255, 255, 0.075); backdrop-filter: blur(6px); }
.hero-stat span { display: block; font-size: 11px; font-weight: 600; letter-spacing: 0.8px; color: rgba(255, 255, 255, 0.62); }
.hero-stat strong { display: block; margin-top: 5px; font-size: 25px; line-height: 1.1; font-weight: 800; color: #fff; font-variant-numeric: tabular-nums; }
.hero-stat small { margin-left: 3px; font-size: 12px; font-weight: 600; color: rgba(255, 255, 255, 0.55); }

/* ---------- Tabs ---------- */
.tab-nav, .tabs > .tab-nav { border-bottom: 1px solid var(--cb-line) !important; margin-bottom: 6px !important; }
button[role="tab"] { font-size: 14px !important; font-weight: 700 !important; color: #7d8594 !important; padding: 10px 14px !important; }
button[role="tab"][aria-selected="true"], button[role="tab"].selected { color: var(--cb-red-dark) !important; }
button[role="tab"][aria-selected="true"]::after, button[role="tab"].selected::after { background: var(--cb-red) !important; height: 3px !important; }

/* ---------- Cards ---------- */
.soft-card {
  background: var(--cb-paper) !important;
  border: 1px solid var(--cb-line) !important;
  border-radius: 20px !important;
  padding: 18px !important;
  box-shadow: 0 10px 30px rgba(22, 32, 44, 0.055) !important;
  gap: 12px !important;
}
.section-head { display: flex; align-items: center; gap: 12px; margin: 2px 0 2px; }
.section-no { flex: none; width: 34px; height: 34px; display: flex; align-items: center; justify-content: center; border-radius: 10px; background: #fdeceb; color: var(--cb-red-dark); font-size: 13px; font-weight: 800; font-variant-numeric: tabular-nums; }
.section-title { font-size: 17px; font-weight: 800; color: var(--cb-ink); line-height: 1.25; }
.section-sub { margin-top: 2px; font-size: 12.5px; color: var(--cb-muted); line-height: 1.5; }

/* ---------- Result summary ---------- */
.result-card { display: flex; align-items: center; gap: 14px; padding: 15px 18px; border-radius: 16px; border: 1px solid transparent; }
.result-icon { flex: none; width: 42px; height: 42px; display: flex; align-items: center; justify-content: center; border-radius: 12px; font-size: 19px; font-weight: 800; }
.result-main { min-width: 0; flex: 1; }
.result-kicker { font-size: 10.5px; font-weight: 800; letter-spacing: 1.4px; text-transform: uppercase; opacity: 0.72; }
.result-title { margin-top: 1px; font-size: 21px; font-weight: 800; line-height: 1.3; color: var(--cb-ink); }
.result-desc { margin-top: 2px; font-size: 12.5px; line-height: 1.55; color: #6b7280; }
.result-conf { flex: none; text-align: right; padding-left: 10px; }
.result-conf span { display: block; font-size: 11px; color: #8b8173; }
.result-conf strong { font-size: 25px; font-weight: 800; line-height: 1.15; font-variant-numeric: tabular-nums; color: var(--cb-ink); }
.result-alert { background: linear-gradient(135deg, #fff5f3 0%, #fffaf8 100%); border-color: #f3c8c2; }
.result-alert .result-icon { background: var(--cb-red); color: #fff; box-shadow: 0 8px 18px rgba(230, 46, 46, 0.25); }
.result-alert .result-kicker { color: var(--cb-red-dark); }
.result-clear { background: linear-gradient(135deg, #eefaf4 0%, #f9fdfb 100%); border-color: #bfe3d1; }
.result-clear .result-icon { background: var(--cb-green); color: #fff; }
.result-clear .result-kicker { color: #0f6b4f; }
.result-idle { background: #f8f5ef; border: 1px dashed #d8cdbc; }
.result-idle .result-icon { background: #ece5d8; color: #8b8173; }
.result-error { background: #fff5f3; border-color: #f3c8c2; }
.result-error .result-icon { background: var(--cb-red-dark); color: #fff; }
.result-error .result-kicker { color: var(--cb-red-dark); }
.meta-strip { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 8px; margin-top: 10px; }
.meta-item { padding: 8px 10px; border-radius: 10px; background: #f8f5ef; border: 1px solid #ebe4d8; }
.meta-item span { display: block; font-size: 10.5px; color: #8b8173; white-space: nowrap; }
.meta-item b { display: block; margin-top: 2px; font-size: 12.5px; font-weight: 700; color: var(--cb-ink); font-variant-numeric: tabular-nums; word-break: break-all; }

/* ---------- Gradio widgets ---------- */
button#detect-btn, #detect-btn button, button#batch-btn, #batch-btn button, button#camera-start-btn, #camera-start-btn button {
  background: linear-gradient(135deg, #e62e2e 0%, #c81e1e 100%) !important;
  color: #fff !important;
  border: none !important;
  font-weight: 700 !important;
  letter-spacing: 0.3px;
  box-shadow: 0 9px 20px rgba(230, 46, 46, 0.24) !important;
}
button#detect-btn:hover, #detect-btn button:hover, button#batch-btn:hover, #batch-btn button:hover, button#camera-start-btn:hover, #camera-start-btn button:hover { filter: brightness(1.06); box-shadow: 0 11px 24px rgba(230, 46, 46, 0.32) !important; }
#input-image, #output-image, #camera-preview { border-radius: 14px !important; overflow: hidden !important; }
#sample-examples { margin-top: 2px !important; }
#sample-examples .gallery-item, #sample-examples img { border-radius: 10px !important; }
#det-table, #batch-table { border-radius: 12px !important; overflow: hidden !important; }
.hint-line { font-size: 12px; line-height: 1.65; color: #8b8173; padding: 2px 4px; }
.hint-line b { color: #5c5346; }

/* ---------- Camera ---------- */
.cam-status { margin-bottom: 4px; }
#camera-source input { font-family: Consolas, "Courier New", monospace !important; font-size: 12.5px !important; }
#camera-events { border-radius: 12px !important; overflow: hidden !important; }
#camera-gallery img { border-radius: 10px !important; }
.cam-live-tip { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 4px; }
.cam-chip { padding: 5px 10px; border-radius: 999px; background: #f8f5ef; border: 1px solid #ebe4d8; font-size: 11.5px; color: #6b6254; }
.cam-chip b { color: var(--cb-ink); }
.cam-chip.red { background: #fff3f1; border-color: #f3c8c2; color: var(--cb-red-dark); }
.notify-box { margin-top: 4px; padding: 12px 13px; border-radius: 13px; background: #fbf8f2; border: 1px solid #ebe4d8; }
.notify-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 12.5px; font-weight: 800; color: var(--cb-ink); margin-bottom: 8px; }
.notify-head small { font-weight: 600; color: #8b8173; font-size: 10.5px; }
.notify-chips { display: flex; flex-direction: column; gap: 6px; }
.notify-chip { display: flex; gap: 8px; align-items: baseline; padding: 6px 9px; border-radius: 9px; font-size: 11.5px; line-height: 1.5; border: 1px solid #ebe4d8; background: #fffdf9; color: #5b6472; word-break: break-all; }
.notify-chip b { font-weight: 800; color: var(--cb-ink); min-width: 32px; }
.notify-chip.ok { border-color: #bfe3d2; background: #f1faf6; color: #14654d; }
.notify-chip.warn { border-color: #f0d9a8; background: #fff9ec; color: #8a5a00; }
.notify-chip.off { color: #8b8173; }
.notify-foot { margin-top: 8px; font-size: 11px; line-height: 1.65; color: #8b8173; }
.notify-foot b { color: #5c5346; }
.notify-flash { margin-top: 8px; padding: 7px 10px; border-radius: 9px; font-size: 11.5px; line-height: 1.55; }
.notify-flash.ok { background: #eef8f3; border: 1px solid #bfe3d2; color: #14654d; }
.notify-flash.err { background: #fff3f1; border: 1px solid #f3c8c2; color: var(--cb-red-dark); }

/* ---------- Batch ---------- */
.batch-summary { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }
.batch-stat { padding: 13px 15px; border-radius: 13px; background: #f8f5ef; border: 1px solid #ebe4d8; }
.batch-stat span { display: block; font-size: 11px; color: #8b8173; }
.batch-stat strong { display: block; margin-top: 3px; font-size: 22px; font-weight: 800; color: var(--cb-ink); font-variant-numeric: tabular-nums; }
.batch-stat.alert strong { color: var(--cb-red-dark); }
#batch-gallery { min-height: 160px; }

/* ---------- Model tab ---------- */
.info-grid { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 10px; }
.info-card { padding: 14px 14px 12px; border-radius: 14px; background: #f8f5ef; border: 1px solid #ebe4d8; }
.info-card span { display: block; font-size: 10.5px; font-weight: 600; color: #8b8173; letter-spacing: 0.4px; }
.info-card strong { display: block; margin-top: 5px; font-size: 22px; font-weight: 800; color: var(--cb-ink); line-height: 1.1; font-variant-numeric: tabular-nums; }
.info-card small { display: block; margin-top: 4px; font-size: 10.5px; color: #9a907f; }
.kv-table { width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 4px; }
.kv-table th { text-align: left; font-size: 11px; letter-spacing: 0.6px; color: #8b8173; font-weight: 700; padding: 9px 10px; border-bottom: 1px solid var(--cb-line); background: #f8f5ef; }
.kv-table td { padding: 9px 10px; border-bottom: 1px solid #f0eae0; color: #344054; vertical-align: top; }
.kv-table td:first-child { font-weight: 700; color: var(--cb-ink); white-space: nowrap; }
.kv-table code, .api-doc code.inline { font-family: Consolas, "Courier New", monospace; font-size: 12px; background: #f3ede2; color: #9c2a21; padding: 2px 6px; border-radius: 5px; }
.method { display: inline-block; min-width: 44px; text-align: center; padding: 2px 7px; border-radius: 6px; font-size: 10.5px; font-weight: 800; letter-spacing: 0.4px; }
.method.get { background: #e7f4ee; color: #0f6b4f; }
.method.post { background: #fdeceb; color: var(--cb-red-dark); }
pre.code-block { margin: 8px 0 0; padding: 13px 15px; border-radius: 12px; background: #141d28; color: #e6edf5; font-family: Consolas, "Courier New", monospace; font-size: 12px; line-height: 1.65; overflow-x: auto; white-space: pre; }
.doc-grid { display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 14px; align-items: start; }
.panel-sub { padding: 15px 16px; border-radius: 14px; background: #fbf8f2; border: 1px solid #ebe4d8; }
.panel-sub h4 { margin: 0 0 8px; font-size: 13px; font-weight: 800; color: var(--cb-ink); }
.panel-sub p { margin: 0 0 6px; font-size: 12.5px; line-height: 1.7; color: #5b6472; }
.footer-note { text-align: center; margin: 18px 0 4px; font-size: 12px; color: #8b8173; line-height: 1.7; }
.footer-note b { color: #5c5346; font-weight: 700; }

/* ---------- Client camera (每台设备用自己的摄像头) ---------- */
.cc-card { background: var(--cb-paper); border: 1px solid var(--cb-line); border-radius: 18px; padding: 14px 16px 15px; box-shadow: 0 10px 30px rgba(22, 32, 44, 0.055); margin: 2px 0 6px; transition: border-color .18s ease, box-shadow .18s ease; }
.cc-card.cc-alarm-on { border-color: #f0a8a0; box-shadow: 0 0 0 3px rgba(230, 46, 46, 0.14), 0 10px 30px rgba(22, 32, 44, 0.055); }
.cc-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; margin-bottom: 10px; }
.cc-title { font-size: 16px; font-weight: 800; color: var(--cb-ink); display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.cc-kicker { font-size: 10.5px; font-weight: 800; letter-spacing: 0.6px; color: var(--cb-red-dark); background: #fdeceb; border-radius: 999px; padding: 3px 9px; }
.cc-sub { margin-top: 3px; font-size: 12px; line-height: 1.55; color: #8b8173; }
.cc-badge { flex: none; font-size: 11.5px; font-weight: 800; padding: 5px 11px; border-radius: 999px; background: #f1ece3; color: #7b7263; border: 1px solid #e3dacb; white-space: nowrap; }
.cc-badge.on { background: #eef8f3; color: #14654d; border-color: #bfe3d2; }
.cc-badge.alarm { background: #e62e2e; color: #fff; border-color: #e62e2e; }
.cc-grid { display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(260px, 1fr); gap: 14px; align-items: start; }
.cc-stage { position: relative; overflow: hidden; border-radius: 14px; background: #101822; aspect-ratio: 16 / 9; border: 1px solid #1f2c3c; }
.cc-stage canvas { display: block; width: 100%; height: 100%; object-fit: contain; background: #101822; }
.cc-placeholder { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 6px; text-align: center; padding: 14px; color: rgba(255, 255, 255, 0.62); font-size: 13px; line-height: 1.7; background: radial-gradient(420px 220px at 50% 40%, rgba(230, 46, 46, 0.16), transparent 70%); pointer-events: none; }
.cc-placeholder b { color: #fff; font-size: 15px; display: block; }
.cc-placeholder.hide { display: none; }
.cc-alert { position: absolute; left: 12px; top: 12px; padding: 7px 13px; border-radius: 10px; background: #e62e2e; color: #fff; font-size: 13px; font-weight: 800; letter-spacing: 0.3px; box-shadow: 0 8px 22px rgba(230, 46, 46, 0.45); opacity: 0; transform: translateY(-6px); transition: opacity .18s ease, transform .18s ease; pointer-events: none; }
.cc-alert.show { opacity: 1; transform: translateY(0); }
.cc-live-chip { position: absolute; right: 12px; top: 12px; padding: 4px 10px; border-radius: 999px; font-size: 11px; font-weight: 700; color: #fff; background: rgba(16, 24, 34, 0.62); backdrop-filter: blur(4px); border: 1px solid rgba(255, 255, 255, 0.16); display: none; }
.cc-live-chip.show { display: block; }
.cc-stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; }
.cc-stat { padding: 8px 10px; border-radius: 10px; background: #f8f5ef; border: 1px solid #ebe4d8; }
.cc-stat span { display: block; font-size: 10.5px; color: #8b8173; white-space: nowrap; }
.cc-stat strong { display: block; margin-top: 2px; font-size: 17px; font-weight: 800; color: var(--cb-ink); font-variant-numeric: tabular-nums; line-height: 1.2; }
.cc-controls { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; margin-top: 10px; }
.cc-controls label { display: flex; flex-direction: column; gap: 3px; font-size: 11px; font-weight: 700; color: #6b6254; }
.cc-controls input, .cc-controls select { width: 100%; box-sizing: border-box; padding: 6px 8px; border-radius: 9px; border: 1px solid #ddd4c4; background: #fffdf9; font-size: 12.5px; color: var(--cb-ink); font-family: inherit; }
.cc-actions { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 11px; }
.cc-btn { border: 1px solid #ddd4c4; background: #fffdf9; color: var(--cb-ink); font-weight: 700; font-size: 12.5px; padding: 9px 14px; border-radius: 11px; cursor: pointer; font-family: inherit; transition: filter .15s ease, box-shadow .15s ease; }
.cc-btn:hover:not(:disabled) { filter: brightness(0.97); }
.cc-btn:disabled { opacity: 0.48; cursor: not-allowed; }
.cc-btn-primary { background: linear-gradient(135deg, #e62e2e 0%, #c81e1e 100%); border: none; color: #fff; box-shadow: 0 9px 20px rgba(230, 46, 46, 0.24); flex: 1; min-width: 128px; }
.cc-btn-primary:hover:not(:disabled) { filter: brightness(1.06); box-shadow: 0 11px 24px rgba(230, 46, 46, 0.32); }
.cc-msg { margin-top: 9px; font-size: 11.5px; line-height: 1.6; border-radius: 9px; padding: 7px 10px; display: none; word-break: break-word; }
.cc-msg.show { display: block; }
.cc-msg.ok { background: #eef8f3; border: 1px solid #bfe3d2; color: #14654d; }
.cc-msg.err { background: #fff3f1; border: 1px solid #f3c8c2; color: var(--cb-red-dark); }
.cc-msg.info { background: #fbf8f2; border: 1px solid #ebe4d8; color: #5b6472; }
.cc-tip { margin-top: 9px; font-size: 11px; line-height: 1.65; color: #8b8173; }
.cc-tip code { font-family: Consolas, "Courier New", monospace; font-size: 11px; background: #f3ede2; color: #9c2a21; padding: 1px 5px; border-radius: 4px; word-break: break-all; }
.cc-tip.cc-tip-warn { color: #8a5a00; background: #fff9ec; border: 1px solid #f0d9a8; border-radius: 9px; padding: 7px 10px; }

@media (max-width: 960px) {
  .hero h1 { font-size: 34px; }
  .hero-stats, .info-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .meta-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .doc-grid { grid-template-columns: 1fr; }
  .cc-grid { grid-template-columns: 1fr; }
}
@media (max-width: 640px) {
  #hero { padding: 24px 20px 20px; border-radius: 18px; }
  .hero h1 { font-size: 28px; }
  .batch-summary { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .result-conf { display: none; }
  .cc-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
"""


# ---------------------------------------------------------------------------
# HTML 片段
# ---------------------------------------------------------------------------
def _fmt_pct(value) -> str:
    try:
        return f"{float(value) * 100:.1f}%"
    except (TypeError, ValueError):
        return "—"


def _fmt_num(value, digits: int = 2, suffix: str = "") -> str:
    try:
        return f"{float(value):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return "—"


def _metrics(info: dict) -> dict:
    return info.get("val_metrics") or {}


def render_hero(info: dict) -> str:
    m = _metrics(info)
    return f"""
    <div id="hero">
      <div class="hero-inner">
        <div class="hero-top">
          <div class="hero-eyebrow"><span class="hero-dot"></span>PUBLIC SAFETY VISION · 公共场所安全巡检</div>
          <div class="hero-tags">
            <span class="hero-tag">YOLO26n</span>
            <span class="hero-tag">单类 cig_butt</span>
            <span class="hero-tag">Flask JSON API + Gradio</span>
          </div>
        </div>
        <h1 class="hero-title"><em>烟头</em>智能检测系统</h1>
        <p class="hero-sub">面向公共场所违规吸烟与火灾隐患巡查场景：上传图片即可自动定位烟头，输出像素级边界框、置信度与结构化 JSON 结果，帮助监管人员从“人工盯屏”转向“自动预警”。</p>
        <div class="hero-stats">
          <div class="hero-stat"><span>验证集 mAP@50</span><strong>{_fmt_pct(m.get('map50'))}</strong></div>
          <div class="hero-stat"><span>验证集 mAP@50-95</span><strong>{_fmt_pct(m.get('map50_95'))}</strong></div>
          <div class="hero-stat"><span>精确率 Precision</span><strong>{_fmt_pct(m.get('precision'))}</strong></div>
          <div class="hero-stat"><span>召回率 Recall</span><strong>{_fmt_pct(m.get('recall'))}</strong></div>
        </div>
      </div>
    </div>"""


def section_head(no: str, title: str, sub: str = "") -> str:
    sub_html = f'<div class="section-sub">{html.escape(sub)}</div>' if sub else ""
    return f"""
    <div class="section-head">
      <div class="section-no">{html.escape(no)}</div>
      <div><div class="section-title">{html.escape(title)}</div>{sub_html}</div>
    </div>"""


def idle_summary(title: str = "上传一张图片开始识别",
                 desc: str = "支持 JPG / PNG / BMP / WEBP。检测到烟头后将以红框定位，并给出置信度与坐标。") -> str:
    return f"""
    <div class="result-card result-idle">
      <div class="result-icon">?</div>
      <div class="result-main">
        <div class="result-kicker">WAITING · 等待检测</div>
        <div class="result-title">{html.escape(title)}</div>
        <div class="result-desc">{html.escape(desc)}</div>
      </div>
    </div>"""


def error_summary(message: str) -> str:
    return f"""
    <div class="result-card result-error">
      <div class="result-icon">!</div>
      <div class="result-main">
        <div class="result-kicker">ERROR · 检测失败</div>
        <div class="result-title">无法完成检测</div>
        <div class="result-desc">{html.escape(message)}</div>
      </div>
    </div>"""


def result_summary(result: dict) -> str:
    count = int(result.get("count", 0))
    max_conf = float(result.get("max_confidence", 0.0))
    model = result.get("model", {})
    size = result.get("image_size", {})
    th = result.get("thresholds", {})
    total_ms = result.get("total_ms", result.get("inference_ms", 0))
    if count > 0:
        cls = "result-alert"
        icon = "!"
        kicker = "DETECTION ALERT · 发现目标"
        title = f"检测到 {count} 个烟头"
        desc = result.get("alert", "发现烟头，请及时清理并核查吸烟行为")
    else:
        cls = "result-clear"
        icon = "OK"
        kicker = "ALL CLEAR · 未发现目标"
        title = "未检测到烟头"
        desc = f"当前 conf={th.get('conf', DEFAULT_CONF):.2f} 下未发现烟头；如需复检可适当降低置信度阈值。"
    conf_block = (
        f'<div class="result-conf"><span>最高置信度</span><strong>{max_conf * 100:.1f}%</strong></div>'
        if count > 0 else ""
    )
    return f"""
    <div class="result-card {cls}">
      <div class="result-icon">{icon}</div>
      <div class="result-main">
        <div class="result-kicker">{kicker}</div>
        <div class="result-title">{html.escape(title)}</div>
        <div class="result-desc">{html.escape(desc)}</div>
      </div>
      {conf_block}
    </div>
    <div class="meta-strip">
      <div class="meta-item"><span>模型</span><b>{html.escape(str(model.get('name', 'YOLO26n')))}</b></div>
      <div class="meta-item"><span>推理设备</span><b>{html.escape(str(model.get('device', '—')))}</b></div>
      <div class="meta-item"><span>端到端耗时</span><b>{_fmt_num(total_ms, 1, ' ms')}</b></div>
      <div class="meta-item"><span>图片尺寸</span><b>{size.get('width', '—')} × {size.get('height', '—')}</b></div>
      <div class="meta-item"><span>conf / iou</span><b>{th.get('conf', 0):.2f} / {th.get('iou', 0):.2f}</b></div>
    </div>"""


def _empty_single_df() -> pd.DataFrame:
    return pd.DataFrame([], columns=SINGLE_HEADERS)


def _empty_batch_df() -> pd.DataFrame:
    return pd.DataFrame([], columns=BATCH_HEADERS)


def _single_df(result: dict) -> pd.DataFrame:
    rows = []
    for d in result.get("detections", []):
        x1, y1, x2, y2 = d["bbox_xyxy"]
        rows.append([d["id"], d["class_name"], d["class_name_cn"], round(d["confidence"], 4), x1, y1, x2, y2])
    return pd.DataFrame(rows, columns=SINGLE_HEADERS)


def _public_result(result: dict) -> dict:
    """去掉体积较大的 Base64 字段，用于界面上的 JSON 展示。"""
    return {k: v for k, v in result.items() if k != "annotated_image"}


def run_single(image, conf, iou):
    if image is None:
        return None, idle_summary(), _empty_single_df(), {}
    t0 = time.perf_counter()
    try:
        annotated, result = get_detector().detect_and_annotate(
            image, conf=conf, iou=iou, filename="webui_upload"
        )
        result["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return annotated, result_summary(result), _single_df(result), _public_result(result)
    except Exception as exc:
        message = str(exc)
        return None, error_summary(message), _empty_single_df(), {"success": False, "error": message}


def clear_single():
    return None, idle_summary(), _empty_single_df(), {}, DEFAULT_CONF, DEFAULT_IOU


def batch_idle(title: str = "还没有批量检测结果",
             desc: str = "一次选择多张图片，系统会逐张检测并生成带框预览、汇总表与可下载的 JSON 报告。") -> str:
    return f"""
    <div class="result-card result-idle">
      <div class="result-icon">#</div>
      <div class="result-main">
        <div class="result-kicker">BATCH · 批量检测</div>
        <div class="result-title">{html.escape(title)}</div>
        <div class="result-desc">{html.escape(desc)}</div>
      </div>
    </div>"""


def _batch_summary(total: int, with_det: int, total_dets: int, elapsed_ms: float) -> str:
    return f"""
    <div class="batch-summary">
      <div class="batch-stat"><span>已处理图片</span><strong>{total}</strong></div>
      <div class="batch-stat alert"><span>含烟头图片</span><strong>{with_det}</strong></div>
      <div class="batch-stat alert"><span>烟头总数</span><strong>{total_dets}</strong></div>
      <div class="batch-stat"><span>批量总耗时</span><strong>{elapsed_ms / 1000:.1f}s</strong></div>
    </div>"""


def _as_path(item) -> Path:
    if isinstance(item, (str, Path)):
        return Path(item)
    if isinstance(item, dict) and item.get("path"):
        return Path(item["path"])
    name = getattr(item, "name", None) or getattr(item, "path", None)
    return Path(str(name))


def run_batch(files, conf, iou):
    if not files:
        return batch_idle("请先选择图片", "点击上方文件框，一次选择一张或多张 JPG / PNG / BMP / WEBP 图片。"), [], _empty_batch_df(), gr.update(visible=False)
    paths = [_as_path(f) for f in files]
    truncated = len(paths) > MAX_BATCH_UI
    paths = paths[:MAX_BATCH_UI]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:4]
    out_dir = OUTPUT_DIR / f"batch_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    gallery: list[tuple] = []
    rows: list[list] = []
    report_items: list[dict] = []
    total_dets = 0
    with_det = 0

    for path in paths:
        try:
            annotated, result = get_detector().detect_and_annotate(
                path, conf=conf, iou=iou, filename=path.name
            )
            count = int(result["count"])
            total_dets += count
            with_det += int(count > 0)
            annotated_path = out_dir / f"{path.stem}_pred.jpg"
            annotated.save(annotated_path, format="JPEG", quality=90)
            caption = f"{path.name} · 烟头 {count} 个"
            gallery.append((annotated, caption))
            rows.append(
                [
                    path.name,
                    f"{result['image_size']['width']}×{result['image_size']['height']}",
                    count,
                    round(float(result["max_confidence"]), 4),
                    round(float(result["inference_ms"]), 1),
                    "发现烟头" if count else "未发现",
                ]
            )
            item = _public_result(result)
            item["annotated_file"] = str(annotated_path.relative_to(PROJECT_ROOT))
            report_items.append(item)
        except Exception as exc:
            message = str(exc)
            rows.append([path.name, "—", 0, 0.0, 0.0, f"失败：{message}"])
            report_items.append({"success": False, "filename": path.name, "error": message})

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    report = {
        "success": True,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "thresholds": {"conf": float(conf), "iou": float(iou)},
        "total_images": len(paths),
        "images_with_detection": with_det,
        "total_detections": total_dets,
        "elapsed_ms": round(elapsed_ms, 2),
        "truncated_to": MAX_BATCH_UI if truncated else None,
        "results": report_items,
    }
    report_path = OUTPUT_DIR / f"batch_report_{stamp}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = _batch_summary(len(paths), with_det, total_dets, elapsed_ms)
    if truncated:
        summary += f'<div class="hint-line">单次界面最多处理 {MAX_BATCH_UI} 张，其余图片已忽略。</div>'
    return summary, gallery, pd.DataFrame(rows, columns=BATCH_HEADERS), gr.update(value=str(report_path), visible=True)


def render_model_info(info: dict) -> str:
    m = _metrics(info)
    speed = m.get("speed_ms") or info.get("speed_ms") or {}
    infer_ms = speed.get("inference", info.get("single_image_inference_ms"))
    train_cfg = info.get("train_config") or {}
    dataset = info.get("dataset") or {}

    cards = f"""
    <div class="info-grid">
      <div class="info-card"><span>mAP@50</span><strong>{_fmt_pct(m.get('map50'))}</strong><small>验证集 200 张</small></div>
      <div class="info-card"><span>mAP@50-95</span><strong>{_fmt_pct(m.get('map50_95'))}</strong><small>定位质量综合指标</small></div>
      <div class="info-card"><span>Precision</span><strong>{_fmt_pct(m.get('precision'))}</strong><small>查准率</small></div>
      <div class="info-card"><span>Recall</span><strong>{_fmt_pct(m.get('recall'))}</strong><small>查全率</small></div>
      <div class="info-card"><span>mAP@75</span><strong>{_fmt_pct(m.get('map75'))}</strong><small>严格 IoU 阈值</small></div>
      <div class="info-card"><span>单图推理</span><strong>{_fmt_num(infer_ms, 1, ' ms')}</strong><small>GPU 批量验证均值</small></div>
    </div>"""

    per_class = m.get("per_class") or {}
    class_rows = ""
    for name, item in per_class.items():
        class_rows += (
            f"<tr><td>{html.escape(str(name))}</td><td>{_fmt_pct(item.get('precision'))}</td>"
            f"<td>{_fmt_pct(item.get('recall'))}</td><td>{_fmt_pct(item.get('ap50'))}</td>"
            f"<td>{_fmt_pct(item.get('ap50_95'))}</td></tr>"
        )
    if not class_rows:
        class_rows = '<tr><td>cig_butt</td><td>—</td><td>—</td><td>—</td><td>—</td></tr>'

    train_rows = [
        ("模型结构", html.escape(str(info.get("model_name", "YOLO26n")))),
        ("训练框架", html.escape(str(info.get("framework", "Ultralytics YOLO26")))),
        ("基础权重", html.escape(str(train_cfg.get("weights", "yolo26n.pt")))),
        ("训练轮次", html.escape(str(train_cfg.get("epochs", "—")))),
        ("输入尺寸", html.escape(str(train_cfg.get("imgsz", "—")))),
        ("Batch / Seed", f"{html.escape(str(train_cfg.get('batch', '—')))} / {html.escape(str(train_cfg.get('seed', '—')))}"),
        ("权重文件", f"<code>models/{html.escape(str(info.get('weights_file', 'best.pt')))}</code> · {_fmt_num(info.get('weights_size_mb'), 1, ' MB')}"),
        ("训练数据", f"train {dataset.get('train_images', 2000)} 张 · val {dataset.get('val_images', 200)} 张 · real_test {dataset.get('test_images', 10)} 张"),
        ("评估时间", html.escape(str(info.get("evaluated_at", "—")))),
    ]
    train_html = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in train_rows)

    return f"""
    <div class="section-head">
      <div class="section-no">03</div>
      <div><div class="section-title">模型表现与训练配置</div><div class="section-sub">指标来自 {html.escape(str(info.get('val_split', 'dataset/images/val')))} 上的官方验证流程</div></div>
    </div>
    {cards}
    <div class="doc-grid" style="margin-top:14px;">
      <div class="panel-sub">
        <h4>各类别指标（Box）</h4>
        <table class="kv-table">
          <thead><tr><th>类别</th><th>Precision</th><th>Recall</th><th>AP@50</th><th>AP@50-95</th></tr></thead>
          <tbody>{class_rows}</tbody>
        </table>
      </div>
      <div class="panel-sub">
        <h4>训练与权重信息</h4>
        <table class="kv-table"><tbody>{train_html}</tbody></table>
      </div>
    </div>"""


def render_api_docs(info: dict) -> str:
    base = f"{url_scheme()}://{display_host(API_HOST)}:{API_PORT}"
    return f"""
    <div class="section-head" style="margin-top:6px;">
      <div class="section-no">API</div>
      <div><div class="section-title">Flask JSON 接口说明</div><div class="section-sub">WebUI 与 API 共用同一个检测引擎；all 模式下同时启动两个端口</div></div>
    </div>
    <div class="doc-grid">
      <div class="panel-sub">
        <h4>接口列表</h4>
        <table class="kv-table">
          <thead><tr><th>方法</th><th>路径</th><th>说明</th></tr></thead>
          <tbody>
            <tr><td><span class="method get">GET</span></td><td><code> /health </code></td><td>服务与模型健康检查，模型未就绪返回 503</td></tr>
            <tr><td><span class="method get">GET</span></td><td><code> /api/model </code></td><td>模型信息、验证集指标与运行设备</td></tr>
            <tr><td><span class="method post">POST</span></td><td><code> /api/detect </code></td><td>multipart 上传字段 <code class="inline">image</code> 或 <code class="inline">file</code>，可传 conf / iou / imgsz / save / return_image</td></tr>
            <tr><td><span class="method post">POST</span></td><td><code> /api/detect/base64 </code></td><td>JSON 传入 <code class="inline">{{"image": "data:image/jpeg;base64,..."}}</code></td></tr>
            <tr><td><span class="method post">POST</span></td><td><code> /api/detect/batch </code></td><td>字段 <code class="inline">images</code> 多图批量检测（每次 ≤ 20 张）</td></tr>
            <tr><td><span class="method post">POST</span></td><td><code> /api/camera/start </code></td><td>启动摄像头/视频流监控：<code class="inline">{{"source": "0", "conf": 0.25, "imgsz": 640, "alarm_frames": 3, "cooldown": 10}}</code></td></tr>
            <tr><td><span class="method post">POST</span></td><td><code> /api/camera/stop </code></td><td>停止摄像头监控并释放设备</td></tr>
            <tr><td><span class="method get">GET</span></td><td><code> /api/camera/status </code></td><td>监控状态：帧率、已处理帧、报警次数与最近事件</td></tr>
            <tr><td><span class="method get">GET</span></td><td><code> /api/camera/stream </code></td><td>MJPEG 实时画面流（带检测框，浏览器可直接打开）</td></tr>
            <tr><td><span class="method get">GET</span></td><td><code> /api/camera/frame </code> · <code> /api/camera/events </code></td><td>最新一帧 JPEG；最近报警事件与抓拍链接</td></tr>
            <tr><td><span class="method post">POST</span></td><td><code> /api/camera/client-alarm </code></td><td>浏览器端（各设备自己的摄像头）报警上报：保存带框抓拍、记录事件并触发邮件/短信通知（同一来源按 cooldown 去抖）</td></tr>
            <tr><td><span class="method get">GET</span></td><td><code> /api/notify/status </code></td><td>报警通知（邮件/短信）渠道是否就绪、冷却设置与最近发送记录</td></tr>
            <tr><td><span class="method post">POST</span></td><td><code> /api/notify/test </code></td><td>发送测试通知（可选 <code class="inline">{{"channels": ["email"]}}</code>），验证邮件/短信渠道</td></tr>
            <tr><td><span class="method get">GET</span></td><td><code> /api/example </code></td><td>动态返回当前地址的 curl / Python 调用示例</td></tr>
          </tbody>
        </table>
        <h4 style="margin-top:14px;">返回字段（核心）</h4>
        <p><code class="inline">count</code> 烟头数量 · <code class="inline">detected</code> 是否发现 · <code class="inline">max_confidence</code> 最高置信度 · <code class="inline">alert</code> 中文预警语 · <code class="inline">detections[]</code> 含 <code class="inline">confidence</code>、<code class="inline">bbox_xyxy</code>（像素）、<code class="inline">bbox_xywh_norm</code>（归一化中心点格式）· <code class="inline">annotated_image</code> 带框图 data URL · <code class="inline">inference_ms</code> / <code class="inline">total_ms</code> 耗时。</p>
      </div>
      <div class="panel-sub">
        <h4>快速调用</h4>
        <pre class="code-block">curl -X POST "{base}/api/detect" \\
  -F "image=@sample.jpg" \\
  -F "conf=0.25" \\
  -F "return_image=1"</pre>
        <pre class="code-block">import requests

resp = requests.post(
    "{base}/api/detect",
    files={{"image": open("sample.jpg", "rb")}},
    data={{"conf": 0.25}},
    timeout=30,
)
data = resp.json()
print(data["count"], data["detections"])</pre>
        <h4 style="margin-top:14px;">摄像头实时监控</h4>
        <pre class="code-block"># 1) 启动：本机摄像头 0，或换成 rtsp://user:pass@ip:554/...
curl -X POST "{base}/api/camera/start" \\
  -H "Content-Type: application/json" \\
  -d '{{"source": "0", "conf": 0.25, "alarm_frames": 3, "cooldown": 10}}'

# 2) 浏览器直接打开 MJPEG 实时流（带检测框）
{base}/api/camera/stream

# 3) 查看状态/报警事件，停止监控
curl "{base}/api/camera/status"
curl -X POST "{base}/api/camera/stop"

# 4) 报警通知（邮件/短信）：查看渠道状态、发送测试通知
curl "{base}/api/notify/status"
curl -X POST "{base}/api/notify/test"</pre>
        <p style="margin-top:10px;">API 服务地址：<code class="inline">{base}</code>；健康检查：<code class="inline">{base}/health</code>。单独启动 API：<code class="inline">python api.py</code>。</p>
      </div>
    </div>"""


def _plot_component(path: Path, label: str):
    if path.exists():
        return gr.Image(value=str(path), label=label, interactive=False, container=True, height=360)
    return gr.Markdown(f"**{label}**：尚未生成，请先运行 `evaluate.py`。")


# ---------------------------------------------------------------------------
# 摄像头实时监控（Tab 03）
# ---------------------------------------------------------------------------
_CAMERA_UI_CACHE = {"seq": -1, "status_html": "", "events_key": None, "gallery_key": None, "notify_html": ""}


def _notify_status_label(status: str) -> str:
    return {"sent": "已发送", "failed": "失败", "simulated": "演练预览"}.get(str(status), str(status))


def _notify_panel_html(status: dict | None = None, flash: str | None = None, flash_kind: str = "ok") -> str:
    """报警通知面板：展示邮件/短信渠道是否就绪、最近一次发送结果与配置入口。"""
    status = status or get_notifier().get_status()
    master_on = bool(status.get("enabled"))
    dry_run = bool(status.get("dry_run"))
    chips = []
    for ch in status.get("channels", []) or []:
        label = html.escape(str(ch.get("label") or ch.get("name") or ""))
        if not ch.get("enabled"):
            cls, text = "off", "未配置（编辑 notify_config.json）"
        elif ch.get("ready"):
            cls, text = "ok", f"已就绪 · {ch.get('detail', '')}"
        elif dry_run:
            cls, text = "warn", f"演练模式（配置不完整：{ch.get('detail', '')}）"
        else:
            cls, text = "warn", f"配置不完整：{ch.get('detail', '')}"
        if ch.get("ready") and dry_run:
            text += "（当前为演练模式，仅写预览文件）"
        chips.append(f'<div class="notify-chip {cls}"><b>{label}</b><span>{html.escape(text)}</span></div>')

    last = status.get("last") or {}
    if last:
        when = html.escape(str(last.get("time", "")).replace("T", " ")[:19])
        chan = html.escape(str(last.get("channel_label") or last.get("channel") or ""))
        state = html.escape(_notify_status_label(last.get("status", "")))
        detail = html.escape(str(last.get("detail", ""))[:80])
        last_line = f'{when} · {chan} {state} · {detail}'
    else:
        last_line = "暂无（触发烟头报警后自动发送，也可点下方按钮发送测试通知）"

    state_chip = "已启用" if master_on else "已关闭"
    mode = " · 演练模式" if dry_run else ""
    foot = (
        f'<div class="notify-foot">'
        f'<div>最近通知：{last_line}</div>'
        f'<div>冷却 <b>{html.escape(str(status.get("cooldown", 60)))}</b> 秒 · 最少 <b>{html.escape(str(status.get("min_count", 1)))}</b> 个目标 · '
        f'配置文件 <b>notify_config.json</b>（修改后需重启服务）</div>'
        f'</div>'
    )
    flash_html = ""
    if flash:
        kind = "ok" if flash_kind == "ok" else "err"
        flash_html = f'<div class="notify-flash {kind}">{html.escape(str(flash))}</div>'
    return (
        f'<div class="notify-box" id="camera-notify-box">'
        f'<div class="notify-head"><span>报警通知 · 邮件 / 短信</span><small>{state_chip}{mode}</small></div>'
        f'<div class="notify-chips">{"".join(chips)}</div>'
        f'{foot}{flash_html}</div>'
    )


_NOTIFY_FLASH_TTL = 10.0


def _current_notify_panel(flash: str | None = None, flash_kind: str = "ok") -> str:
    """生成通知面板；测试按钮的提示消息保留 10 秒，避免被 0.25 秒轮询立即覆盖。"""
    if flash is None:
        cached = _CAMERA_UI_CACHE.get("notify_flash")
        if cached:
            text, kind, expire = cached
            if time.time() <= expire:
                flash, flash_kind = text, kind
            else:
                _CAMERA_UI_CACHE.pop("notify_flash", None)
    return _notify_panel_html(get_notifier().get_status(), flash=flash, flash_kind=flash_kind)


def notify_test_ui():
    """WebUI「发送测试通知」：同步发送一条测试通知并回显结果。"""
    notifier = get_notifier()
    try:
        res = notifier.send_test()
        kind = "ok" if res.get("success") else "err"
        msg = str(res.get("message") or "")
    except Exception as exc:  # noqa: BLE001
        kind, msg = "err", f"发送测试通知异常: {exc}"
    if msg:
        _CAMERA_UI_CACHE["notify_flash"] = (msg, kind, time.time() + _NOTIFY_FLASH_TTL)
    panel = _current_notify_panel()
    _CAMERA_UI_CACHE["notify_html"] = panel
    return panel


def _cam_card(kind: str, title: str, desc: str) -> str:
    """复用单图检测结果卡样式输出摄像头状态卡。"""
    if kind == "alert":
        cls, icon, kicker = "result-alert", "!", "ALARM · 实时报警"
    elif kind == "clear":
        cls, icon, kicker = "result-clear", "✓", "LIVE · 实时监控"
    elif kind == "error":
        cls, icon, kicker = "result-error", "×", "CAMERA ERROR"
    else:
        cls, icon, kicker = "result-idle", "●", "CAMERA MONITOR"
    return (
        f'<div class="result-card {cls} cam-status">'
        f'<div class="result-icon">{icon}</div>'
        f'<div class="result-main"><div class="result-kicker">{kicker}</div>'
        f'<div class="result-title">{title}</div><div class="result-desc">{desc}</div></div></div>'
    )


def _camera_metrics(status: dict) -> str:
    conf = status.get("conf", DEFAULT_CONF)
    source = html.escape(str(status.get("source") or "-"))
    last_alarm = status.get("last_alarm") or {}
    if last_alarm:
        last_alarm_txt = html.escape(str(last_alarm.get("timestamp", "")).replace("T", " ")[:19])
    else:
        last_alarm_txt = "暂无"
    items = [
        ("帧率", f"{status.get('fps', 0)} FPS"),
        ("已处理帧数", str(status.get("frames_processed", 0))),
        ("累计检出烟头", str(status.get("total_detections", 0))),
        ("报警次数", str(status.get("alarm_count", 0))),
        ("单帧推理", f"{status.get('last_inference_ms', 0)} ms"),
    ]
    items2 = [
        ("视频源", source),
        ("当前画面烟头", str(status.get("last_count", 0))),
        ("连续检出 / 阈值", f"{status.get('detection_streak', 0)} / {status.get('alarm_frames', 3)} 帧"),
        ("最近报警", last_alarm_txt),
        ("阈值 / 输入尺寸", f"conf {conf} · imgsz {status.get('imgsz', CAMERA_IMGSZ)}"),
    ]
    strip1 = "".join(f'<div class="meta-item"><span>{k}</span><b>{v}</b></div>' for k, v in items)
    strip2 = "".join(f'<div class="meta-item"><span>{k}</span><b>{v}</b></div>' for k, v in items2)
    return f'<div class="meta-strip">{strip1}</div><div class="meta-strip" style="margin-top:8px;">{strip2}</div>'


def render_camera_status(status: dict | None = None, error: str | None = None) -> str:
    status = status or {}
    state = str(status.get("state") or "idle")
    running = bool(status.get("running"))
    if error:
        return _cam_card("error", "监控启动失败", html.escape(str(error)))
    if not running:
        if state == "error":
            return _cam_card("error", "摄像头异常", html.escape(str(status.get("last_error") or "无法打开视频源")))
        if state == "ended":
            return _cam_card("idle", "视频文件播放结束", "点击「开始监控」可重新播放；也可改用本机摄像头（0）或 RTSP 地址。")
        if state == "stopped":
            return _cam_card("idle", "监控已停止", "点击「开始监控」重新接入；历史报警抓拍仍保留在右侧事件表与 outputs/camera_events。")
        return _cam_card("idle", "摄像头未开启", "选择视频源（0 = 本机摄像头，或 RTSP / 视频文件路径），点击「开始监控」开始实时检测。")
    if not status.get("connected"):
        if state == "connecting":
            return _cam_card("idle", "正在连接视频源…", "首次出帧可能需要 1~3 秒，请稍候。") + _camera_metrics(status)
        sub = html.escape(str(status.get("last_error") or "视频源断开，正在自动重连..."))
        return _cam_card("idle", "视频源连接中断，正在重连…", sub) + _camera_metrics(status)
    if status.get("alarm_active"):
        card = _cam_card(
            "alert",
            "检测到烟头 · 正在报警",
            f"当前画面检出 {status.get('last_count', 0)} 个烟头，已连续 {status.get('detection_streak', 0)} 帧命中"
            f"（阈值 {status.get('alarm_frames', 3)} 帧）。请及时清理并核查吸烟行为；报警抓拍已自动保存。",
        )
    else:
        card = _cam_card(
            "clear",
            "实时监控中 · 当前画面未发现烟头",
            f"视频源 {html.escape(str(status.get('source', '')))} · 最近一次最高置信度 {status.get('last_confidence', 0)}",
        )
    return card + _camera_metrics(status)


def _camera_gallery_files(limit: int = 4) -> list[str]:
    try:
        if not CAMERA_EVENT_DIR.exists():
            return []
        files = sorted(
            CAMERA_EVENT_DIR.glob("alarm_*.jpg"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return [str(p) for p in files[:limit]]
    except Exception:
        return []


def _camera_events_df(events: list[dict] | None) -> pd.DataFrame:
    rows = []
    for ev in events or []:
        rows.append(
            [
                str(ev.get("timestamp", "")).replace("T", " ")[:19],
                int(ev.get("count", 0)),
                round(float(ev.get("max_confidence", 0.0)), 4),
                str(ev.get("source", "")),
                str(ev.get("snapshot", "") or ""),
            ]
        )
    return pd.DataFrame(rows, columns=CAMERA_EVENT_HEADERS)


def _camera_snapshot_outputs(status: dict, error: str | None = None):
    """统一生成 (预览图, 状态HTML, 事件表, 抓拍画廊, 通知面板)，并同步轮询缓存。"""
    jpeg, seq = get_camera().get_latest_jpeg()
    events = status.get("events", []) or []
    if error:
        preview = placeholder_image("监控启动失败", "请检查视频源地址与设备状态")
    elif jpeg and seq > 0:
        preview = Image.open(BytesIO(jpeg)).convert("RGB")
    elif status.get("running") and not status.get("connected"):
        preview = placeholder_image("正在连接视频源...", str(status.get("source", "")))
    elif status.get("running"):
        preview = placeholder_image("等待画面...", "首次出帧可能需要 1~3 秒")
    else:
        preview = placeholder_image("摄像头未启动", "点击「开始监控」接入本机摄像头、RTSP 或视频文件")
    status_html = render_camera_status(status, error=error)
    df = _camera_events_df(events)
    files = _camera_gallery_files()
    ekey = (len(events), events[0].get("event_id") if events else None, status.get("alarm_count"))
    _CAMERA_UI_CACHE["seq"] = seq if (jpeg and seq > 0) else -1
    _CAMERA_UI_CACHE["status_html"] = status_html
    _CAMERA_UI_CACHE["events_key"] = ekey
    _CAMERA_UI_CACHE["gallery_key"] = tuple(files)
    notify_html = _current_notify_panel()
    _CAMERA_UI_CACHE["notify_html"] = notify_html
    return preview, status_html, df, files, notify_html


def camera_start_ui(source, conf, alarm_frames, cooldown, imgsz=CAMERA_IMGSZ):
    error = None
    try:
        start_camera(
            source=source, conf=float(conf), iou=DEFAULT_IOU, imgsz=imgsz,
            alarm_frames=int(alarm_frames), cooldown=float(cooldown), loop_video=True,
        )
    except Exception as exc:
        error = str(exc)
    status = get_camera().get_status(include_events=True)
    return _camera_snapshot_outputs(status, error=error)


def camera_stop_ui():
    error = None
    try:
        stop_camera()
    except Exception as exc:
        error = str(exc)
    status = get_camera().get_status(include_events=True)
    return _camera_snapshot_outputs(status, error=error)


def camera_poll_ui():
    """Timer 轮询：仅当画面/状态/事件/抓拍/通知有变化时才推送更新，空闲时几乎零开销。"""
    status = get_camera().get_status(include_events=True)
    jpeg, seq = get_camera().get_latest_jpeg()
    if jpeg is not None and seq > 0 and seq != _CAMERA_UI_CACHE["seq"]:
        _CAMERA_UI_CACHE["seq"] = seq
        preview_out = Image.open(BytesIO(jpeg)).convert("RGB")
    elif _CAMERA_UI_CACHE["seq"] == -1 and (not status.get("running")) and _CAMERA_UI_CACHE.get("was_running"):
        # 监控自行结束（视频播完/异常）时恢复占位图
        preview_out = placeholder_image("摄像头未运行", "点击「开始监控」重新接入")
        _CAMERA_UI_CACHE["seq"] = -2
    else:
        preview_out = gr.update()
    _CAMERA_UI_CACHE["was_running"] = bool(status.get("running"))

    status_html = render_camera_status(status)
    if status_html != _CAMERA_UI_CACHE["status_html"]:
        _CAMERA_UI_CACHE["status_html"] = status_html
        status_out = status_html
    else:
        status_out = gr.update()

    events = status.get("events", []) or []
    ekey = (len(events), events[0].get("event_id") if events else None, status.get("alarm_count"))
    if ekey != _CAMERA_UI_CACHE["events_key"]:
        _CAMERA_UI_CACHE["events_key"] = ekey
        events_out = _camera_events_df(events)
    else:
        events_out = gr.update()

    files = _camera_gallery_files()
    gkey = tuple(files)
    if gkey != _CAMERA_UI_CACHE["gallery_key"]:
        _CAMERA_UI_CACHE["gallery_key"] = gkey
        gallery_out = files
    else:
        gallery_out = gr.update()

    notify_html = _current_notify_panel()
    if notify_html != _CAMERA_UI_CACHE.get("notify_html"):
        _CAMERA_UI_CACHE["notify_html"] = notify_html
        notify_out = notify_html
    else:
        notify_out = gr.update()

    return preview_out, status_out, events_out, gallery_out, notify_out


# ---------------------------------------------------------------------------
# 我的摄像头：每台电脑 / 手机用访问者自己的摄像头（浏览器采集 → 服务端 YOLO 检测）
# ---------------------------------------------------------------------------
def _client_camera_html() -> str:
    """「我的摄像头」面板 HTML（每台设备各自用自己的摄像头，浏览器 getUserMedia 采集）。"""
    replacements = [
        ("__DEF_CONF__", f"{float(DEFAULT_CONF):.2f}"),
        ("__DEF_ALARM_FRAMES__", str(int(CAMERA_ALARM_FRAMES))),
        ("__DEF_COOLDOWN__", str(int(CAMERA_ALARM_COOLDOWN))),
        ("__DEF_INTERVAL__", "200"),
        ("__API_HOST_SHOWN__", display_host(API_HOST)),
        ("__API_PORT_SHOWN__", str(API_PORT)),
        ("__WEBUI_PORT_SHOWN__", str(WEBUI_PORT)),
        ("__SCHEME__", url_scheme()),
    ]
    html = r'''<div class="cc-card" id="cc-card">
  <div class="cc-head">
    <div>
      <div class="cc-title">我的摄像头 <span class="cc-kicker">使用当前这台电脑 / 手机的摄像头</span></div>
      <div class="cc-sub">每台设备用各自的摄像头：点「开启我的摄像头」后由<b>当前浏览器</b>采集画面，逐帧发送到服务器上的 YOLO26 模型检测并回传带框画面；连续多帧检出即报警，并自动上报服务器保存抓拍、推送邮件 / 短信通知。</div>
    </div>
    <div class="cc-badge" id="cc-badge">未开启</div>
  </div>
  <div class="cc-grid">
    <div class="cc-stage">
      <canvas id="cc-canvas" width="960" height="540"></canvas>
      <div class="cc-placeholder" id="cc-placeholder"><b>摄像头未开启</b><span>点击右侧「开启我的摄像头」，浏览器会请求使用本机摄像头权限</span></div>
      <div class="cc-alert" id="cc-alert">发现烟头 · 已报警</div>
      <div class="cc-live-chip" id="cc-live">LIVE · 本机摄像头</div>
    </div>
    <div class="cc-side">
      <div class="cc-stats">
        <div class="cc-stat"><span>处理帧数</span><strong id="cc-frames">0</strong></div>
        <div class="cc-stat"><span>处理帧率 FPS</span><strong id="cc-fps">0.0</strong></div>
        <div class="cc-stat"><span>当前检出</span><strong id="cc-count">0</strong></div>
        <div class="cc-stat"><span>最高置信度</span><strong id="cc-conf-max">—</strong></div>
        <div class="cc-stat"><span>连续检出帧</span><strong id="cc-streak">0</strong></div>
        <div class="cc-stat"><span>报警次数</span><strong id="cc-alarms">0</strong></div>
      </div>
      <div class="cc-controls">
        <label>置信度 conf<input id="cc-conf" type="number" min="0.05" max="0.95" step="0.05" value="__DEF_CONF__"></label>
        <label>推理尺寸 imgsz<select id="cc-imgsz"><option value="512">512</option><option value="640" selected>640</option><option value="800">800</option></select></label>
        <label>连续报警帧数<input id="cc-frames-th" type="number" min="1" max="10" step="1" value="__DEF_ALARM_FRAMES__"></label>
        <label>报警冷却（秒）<input id="cc-cooldown" type="number" min="0" max="60" step="1" value="__DEF_COOLDOWN__"></label>
        <label>检测间隔（毫秒）<input id="cc-interval" type="number" min="80" max="2000" step="20" value="__DEF_INTERVAL__"></label>
      </div>
      <div class="cc-actions">
        <button id="cc-start" type="button" class="cc-btn cc-btn-primary">开启我的摄像头</button>
        <button id="cc-stop" type="button" class="cc-btn" disabled>停止</button>
        <button id="cc-photo-btn" type="button" class="cc-btn">手机拍照检测</button>
        <input id="cc-photo" type="file" accept="image/*" capture="environment" style="display:none">
      </div>
      <div class="cc-msg" id="cc-msg"></div>
      <div class="cc-tip" id="cc-tip"><b>提示：</b>浏览器只允许 <code>localhost</code> 或 HTTPS 页面直接使用摄像头。用 <code>__SCHEME__://__API_HOST_SHOWN__:__WEBUI_PORT_SHOWN__</code> 访问即可直接开启（已生成临时 HTTPS 证书，首次访问点「高级 → 继续前往」）；若仍用 <code>http://</code> 访问：在该设备 Chrome 打开 <code>chrome://flags/#unsafely-treat-insecure-origin-as-secure</code>（Edge 为 <code>edge://flags/</code>），把 <code id="cc-origin">当前页面地址</code> 填入、选 Enabled 并重启浏览器即可；手机等不便改设置的设备可直接用「手机拍照检测」。</div>
    </div>
  </div>
  <video id="cc-video" playsinline muted autoplay style="position:absolute;left:-9999px;top:0;width:1px;height:1px;opacity:0;pointer-events:none;"></video>
</div>'''
    for token, value in replacements:
        html = html.replace(token, value)
    return html


def _client_camera_js() -> str:
    """「我的摄像头」面板的 js_on_load 脚本：getUserMedia 采集 → /api/detect → 连续帧报警 → /api/camera/client-alarm。"""
    js = r"""
(function () {
  if (window.__ccCleanup) { try { window.__ccCleanup(); } catch (e) {} }
  const root = element;
  const q = (id) => root.querySelector('#' + id);
  const card = q('cc-card');
  if (!card) return;
  const API_BASE = location.protocol + '//' + location.hostname + ':' + __API_PORT__;
  const work = document.createElement('canvas');
  const wctx = work.getContext('2d');
  let stream = null, running = false, busy = false, timer = null, flashTimer = null;
  let frames = 0, streak = 0, alarms = 0, lastAlarmAt = 0, fps = 0, lastResultAt = 0, errCount = 0;

  const setText = (id, v) => { const el = q(id); if (el) el.textContent = String(v); };
  const updateBadge = (text, cls) => { const el = q('cc-badge'); if (!el) return; el.textContent = text; el.className = 'cc-badge' + (cls ? ' ' + cls : ''); };
  function msg(text, kind) {
    const el = q('cc-msg'); if (!el) return;
    if (!text) { el.className = 'cc-msg'; el.textContent = ''; return; }
    el.className = 'cc-msg show ' + (kind || 'info');
    el.textContent = text;
  }
  function numVal(id, def, lo, hi) {
    const el = q(id);
    let v = el ? parseFloat(el.value) : NaN;
    if (!isFinite(v)) v = def;
    return Math.min(hi, Math.max(lo, v));
  }
  function clientLabel() {
    try {
      const ua = navigator.userAgent || '';
      const os = /Windows/.test(ua) ? 'Windows' : /Android/.test(ua) ? 'Android' : /iPhone|iPad|Mac OS/.test(ua) ? 'iOS/macOS' : /Linux/.test(ua) ? 'Linux' : '未知系统';
      const br = /Edg\//.test(ua) ? 'Edge' : /Firefox\//.test(ua) ? 'Firefox' : /Chrome\//.test(ua) ? 'Chrome' : /Safari\//.test(ua) ? 'Safari' : '浏览器';
      return os + ' · ' + br;
    } catch (e) { return ''; }
  }
  function showAnnotated(dataUrl) {
    if (!dataUrl) return;
    const img = new Image();
    img.onload = () => {
      const c = q('cc-canvas');
      if (!c) return;
      if (c.width !== img.naturalWidth || c.height !== img.naturalHeight) { c.width = img.naturalWidth; c.height = img.naturalHeight; }
      c.getContext('2d').drawImage(img, 0, 0);
      const ph = q('cc-placeholder'); if (ph) ph.classList.add('hide');
    };
    img.src = dataUrl;
  }
  function flashAlarm(count) {
    const el = q('cc-alert'); if (!el) return;
    el.textContent = '发现烟头（' + count + ' 个）· 已触发报警';
    el.classList.add('show');
    card.classList.add('cc-alarm-on');
    clearTimeout(flashTimer);
    flashTimer = setTimeout(() => { el.classList.remove('show'); card.classList.remove('cc-alarm-on'); }, 2600);
  }
  async function sendAlarm(imageDataUrl, count, maxConf, inferMs, conf, imgsz, alarmFrames, cooldown) {
    if (!imageDataUrl) { msg('已触发页面报警（无带框抓拍图可上报服务器）', 'ok'); return; }
    try {
      const payload = { image: imageDataUrl, count: count, max_confidence: maxConf || 0.01, alarm_frames: alarmFrames, cooldown: cooldown, infer_ms: inferMs || 0, conf: conf, imgsz: imgsz, client: clientLabel() };
      const resp = await fetch(API_BASE + '/api/camera/client-alarm', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
      const j = await resp.json();
      if (resp.ok && j.success) {
        if (j.data && j.data.skipped) msg('页面已报警（服务器冷却中，未重复记录：' + (j.message || '') + '）', 'info');
        else msg('已触发报警并上报服务器：带框抓拍已保存，邮件 / 短信通知已入队。', 'ok');
      } else {
        msg('页面已报警，但上报服务器失败：' + ((j && j.error && j.error.message) || ('HTTP ' + resp.status)), 'err');
      }
    } catch (e) {
      msg('页面已报警，但上报服务器失败：' + (e && e.message ? e.message : e), 'err');
    }
  }

  function schedule(ms) { clearTimeout(timer); if (!running) return; timer = setTimeout(tick, Math.max(0, ms)); }

  async function tick() {
    if (!running || busy) return;
    busy = true;
    const t0 = performance.now();
    try {
      const video = q('cc-video');
      if (!video || !video.videoWidth) { busy = false; schedule(150); return; }
      const scale = Math.min(1, 960 / video.videoWidth);
      const w = Math.max(2, Math.round(video.videoWidth * scale));
      const h = Math.max(2, Math.round(video.videoHeight * scale));
      if (work.width !== w || work.height !== h) { work.width = w; work.height = h; }
      wctx.drawImage(video, 0, 0, w, h);
      const blob = await new Promise((res) => work.toBlob(res, 'image/jpeg', 0.82));
      if (!running) { busy = false; return; }
      if (!blob) throw new Error('无法截取摄像头画面');
      const conf = numVal('cc-conf', 0.25, 0.05, 0.95);
      const imgsz = Math.round(numVal('cc-imgsz', 640, 320, 1280));
      const fd = new FormData();
      fd.append('image', blob, 'frame.jpg');
      fd.append('conf', String(conf));
      fd.append('imgsz', String(imgsz));
      fd.append('iou', '0.45');
      fd.append('return_image', '1');
      const resp = await fetch(API_BASE + '/api/detect', { method: 'POST', body: fd });
      const j = await resp.json();
      if (!running) { busy = false; return; }
      if (!resp.ok || !j.success) throw new Error((j && j.error && j.error.message) || ('HTTP ' + resp.status));
      errCount = 0;
      const m = q('cc-msg');
      if (m && m.textContent.indexOf('检测请求失败') === 0) msg('');
      handleFrame(j, conf, imgsz);
    } catch (e) {
      errCount += 1;
      msg('检测请求失败：' + (e && e.message ? e.message : e) + '（请确认 Flask API 正在运行且与 WebUI 同机，启动方式：python app.py）', 'err');
      if (errCount >= 5) { busy = false; stop('连续 5 次检测请求失败，已停止摄像头'); return; }
    }
    busy = false;
    const interval = numVal('cc-interval', 200, 80, 5000);
    schedule(Math.max(30, interval - (performance.now() - t0)));
  }

  function handleFrame(j, conf, imgsz) {
    frames += 1;
    const now = performance.now();
    if (lastResultAt) { const inst = 1000 / Math.max(1, now - lastResultAt); fps = fps ? fps * 0.8 + inst * 0.2 : inst; }
    lastResultAt = now;
    const count = Number(j.count || 0);
    const mc = Number(j.max_confidence || 0);
    streak = count > 0 ? streak + 1 : 0;
    setText('cc-frames', frames);
    setText('cc-fps', fps.toFixed(1));
    setText('cc-count', count);
    setText('cc-conf-max', count > 0 ? (mc * 100).toFixed(1) + '%' : '—');
    setText('cc-streak', streak);
    if (j.annotated_image) showAnnotated(j.annotated_image);
    const alarmFrames = Math.round(numVal('cc-frames-th', 3, 1, 60));
    const cooldown = numVal('cc-cooldown', 30, 0, 3600);
    if (count > 0 && streak >= alarmFrames && (Date.now() - lastAlarmAt) >= cooldown * 1000) {
      lastAlarmAt = Date.now();
      alarms += 1;
      setText('cc-alarms', alarms);
      flashAlarm(count);
      sendAlarm(j.annotated_image, count, mc, Number(j.inference_ms || 0), conf, imgsz, alarmFrames, cooldown);
    }
  }

  async function start() {
    if (running) return;
    msg('');
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      msg('无法调用摄像头：当前页面不是 localhost / HTTPS 安全环境（HTTP 局域网地址），浏览器会禁止网页使用摄像头。请看卡片底部说明（Chrome / Edge 把本页加入安全来源后重启浏览器），或点击「手机拍照检测」。', 'err');
      const tip = q('cc-tip'); if (tip) tip.classList.add('cc-tip-warn');
      return;
    }
    const sb = q('cc-start'); if (sb) sb.disabled = true;
    updateBadge('正在打开摄像头…', '');
    msg('正在请求摄像头权限，若浏览器弹出提示请点击「允许」…', 'info');
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
    } catch (err) {
      const map = { NotAllowedError: '摄像头权限被拒绝，请在浏览器地址栏允许摄像头访问后重试', NotFoundError: '未检测到摄像头设备', NotReadableError: '摄像头被其他程序占用或硬件异常', OverconstrainedError: '摄像头不支持请求的分辨率', SecurityError: '浏览器安全限制：请使用 localhost 或 HTTPS 访问' };
      msg('打开摄像头失败：' + (map[err.name] || ((err.name || 'Error') + ' - ' + (err.message || ''))), 'err');
      updateBadge('未开启', '');
      if (sb) sb.disabled = false;
      return;
    }
    const video = q('cc-video');
    video.srcObject = stream;
    try { await video.play(); } catch (e) {}
    const t0 = Date.now();
    while (video.videoWidth === 0 && Date.now() - t0 < 4000) { await new Promise((r) => setTimeout(r, 60)); }
    running = true; busy = false; errCount = 0; frames = 0; streak = 0; alarms = 0; fps = 0; lastResultAt = 0;
    setText('cc-frames', '0'); setText('cc-fps', '0.0'); setText('cc-count', '0');
    setText('cc-conf-max', '—'); setText('cc-streak', '0'); setText('cc-alarms', '0');
    const tb = q('cc-stop'); if (tb) tb.disabled = false;
    const live = q('cc-live'); if (live) live.classList.add('show');
    const ph = q('cc-placeholder'); if (ph) ph.classList.add('hide');
    updateBadge('运行中 · ' + (video.videoWidth || '?') + '×' + (video.videoHeight || '?'), 'on');
    msg('摄像头已开启，正在实时检测…（检测由服务器上的 YOLO26 模型完成）', 'info');
    schedule(0);
  }

  function stop(notice) {
    running = false;
    clearTimeout(timer); timer = null; busy = false;
    if (stream) { try { stream.getTracks().forEach((t) => t.stop()); } catch (e) {} stream = null; }
    const v = q('cc-video');
    if (v) { try { v.pause(); } catch (e) {} try { v.srcObject = null; } catch (e) {} }
    const live = q('cc-live'); if (live) live.classList.remove('show');
    const sb = q('cc-start'); if (sb) sb.disabled = false;
    const tb = q('cc-stop'); if (tb) tb.disabled = true;
    const ph = q('cc-placeholder'); if (ph) ph.classList.remove('hide');
    if (notice) { updateBadge('已停止', ''); msg(notice, 'info'); }
  }

  async function detectPhoto(file) {
    if (!file) return;
    const conf = numVal('cc-conf', 0.25, 0.05, 0.95);
    const imgsz = Math.round(numVal('cc-imgsz', 640, 320, 1280));
    msg('正在检测照片「' + file.name + '」…', 'info');
    try {
      const fd = new FormData();
      fd.append('image', file, file.name || 'photo.jpg');
      fd.append('conf', String(conf));
      fd.append('imgsz', String(imgsz));
      fd.append('iou', '0.45');
      fd.append('return_image', '1');
      const resp = await fetch(API_BASE + '/api/detect', { method: 'POST', body: fd });
      const j = await resp.json();
      if (!resp.ok || !j.success) throw new Error((j && j.error && j.error.message) || ('HTTP ' + resp.status));
      const count = Number(j.count || 0), mc = Number(j.max_confidence || 0);
      if (j.annotated_image) showAnnotated(j.annotated_image);
      setText('cc-count', count);
      setText('cc-conf-max', count > 0 ? (mc * 100).toFixed(1) + '%' : '—');
      if (count > 0) {
        const cooldown = numVal('cc-cooldown', 30, 0, 3600);
        const alarmFrames = Math.round(numVal('cc-frames-th', 3, 1, 60));
        flashAlarm(count);
        if (Date.now() - lastAlarmAt >= cooldown * 1000) {
          lastAlarmAt = Date.now();
          alarms += 1;
          setText('cc-alarms', alarms);
          await sendAlarm(j.annotated_image, count, mc, Number(j.inference_ms || 0), conf, imgsz, alarmFrames, cooldown);
        } else {
          msg('检出 ' + count + ' 个烟头（报警冷却中，本次仅页面提示）', 'info');
        }
      } else {
        msg('未检出烟头', 'info');
      }
    } catch (e) {
      msg('照片检测失败：' + (e && e.message ? e.message : e), 'err');
    }
  }

  const originEl = q('cc-origin'); if (originEl) originEl.textContent = location.origin;
  if (!window.isSecureContext) {
    msg('当前通过 HTTP 局域网地址访问：浏览器会禁止网页直接使用摄像头（可改用「手机拍照检测」，或按卡片底部说明把本页地址加入 Chrome / Edge 安全来源）。', 'info');
  }
  q('cc-start').addEventListener('click', start);
  q('cc-stop').addEventListener('click', () => stop('摄像头已停止'));
  q('cc-photo-btn').addEventListener('click', () => q('cc-photo').click());
  q('cc-photo').addEventListener('change', (e) => {
    const f = e.target.files && e.target.files[0];
    detectPhoto(f);
    e.target.value = '';
  });
  window.__ccCleanup = () => { try { stop(); } catch (e) {} };
})();
"""
    return js.replace("__API_PORT__", str(API_PORT))


# ---------------------------------------------------------------------------
# 界面构建
# ---------------------------------------------------------------------------
def build_demo(info: dict | None = None) -> tuple[gr.Blocks, gr.Theme]:
    info = info or get_model_info()
    theme = gr.themes.Soft(
        primary_hue=gr.themes.colors.red,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.stone,
    )

    with gr.Blocks(title="烟头智能检测系统 · YOLO26", fill_width=True, analytics_enabled=False) as demo:
        gr.HTML(render_hero(info))

        with gr.Tabs():
            # ---------------- 单图检测 ----------------
            with gr.Tab("单图检测", id="single"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, min_width=350, elem_classes=["soft-card"]):
                        gr.HTML(section_head("01", "上传待检测图片", "支持上传、拖拽或粘贴剪贴板图片；选择样例可一键体验"))
                        input_image = gr.Image(
                            type="pil",
                            label="待检测图片",
                            sources=["upload", "clipboard"],
                            height=400,
                            elem_id="input-image",
                            placeholder="将图片拖到这里，或点击上传",
                        )
                        with gr.Row():
                            conf_slider = gr.Slider(
                                minimum=0.05, maximum=0.95, value=DEFAULT_CONF, step=0.05,
                                label="置信度阈值 conf", info="越高越严格；越低越灵敏",
                            )
                            iou_slider = gr.Slider(
                                minimum=0.10, maximum=0.95, value=DEFAULT_IOU, step=0.05,
                                label="NMS IoU 阈值", info="兼容参数，YOLO26 默认端到端输出",
                            )
                        with gr.Row():
                            detect_btn = gr.Button("开始检测", variant="primary", scale=2, elem_id="detect-btn")
                            clear_btn = gr.Button("清空", variant="secondary", scale=1)
                        if SAMPLE_FILES:
                            gr.Examples(
                                examples=[[str(p)] for p in SAMPLE_FILES],
                                inputs=[input_image],
                                label="真实场景样例（点击即加载并检测）",
                                examples_per_page=3,
                                cache_examples=False,
                                elem_id="sample-examples",
                            )
                        gr.HTML('<div class="hint-line"><b>提示：</b>检测逻辑仅识别烟头目标；低置信度目标可降低 conf 后复检。样例来自未参与训练的 real_test 真实场景图。</div>')

                    with gr.Column(scale=6, min_width=380):
                        summary_html = gr.HTML(idle_summary())
                        output_image = gr.Image(
                            type="pil", label="检测结果（红框定位）", height=400,
                            interactive=False, elem_id="output-image",
                        )
                        det_table = gr.Dataframe(
                            value=_empty_single_df(), headers=SINGLE_HEADERS,
                            datatype=["number", "str", "str", "number", "number", "number", "number", "number"],
                            column_widths=["9%", "17%", "11%", "15%", "12%", "12%", "12%", "12%"],
                            interactive=False, label="检测明细（像素坐标 x1,y1,x2,y2）", elem_id="det-table", max_height=220,
                        )
                        with gr.Accordion("查看完整 JSON 结果", open=False):
                            det_json = gr.JSON(value={}, label="JSON 输出", open=True, height=300)

                detect_outputs = [output_image, summary_html, det_table, det_json]
                detect_btn.click(run_single, inputs=[input_image, conf_slider, iou_slider], outputs=detect_outputs, show_progress="minimal")
                input_image.change(run_single, inputs=[input_image, conf_slider, iou_slider], outputs=detect_outputs, show_progress="hidden")
                conf_slider.release(run_single, inputs=[input_image, conf_slider, iou_slider], outputs=detect_outputs, show_progress="hidden")
                iou_slider.release(run_single, inputs=[input_image, conf_slider, iou_slider], outputs=detect_outputs, show_progress="hidden")
                clear_btn.click(
                    clear_single, inputs=None,
                    outputs=[input_image, summary_html, det_table, det_json, conf_slider, iou_slider],
                    show_progress="hidden",
                )

            # ---------------- 批量检测 ----------------
            with gr.Tab("批量检测", id="batch"):
                with gr.Column(elem_classes=["soft-card"]):
                    gr.HTML(section_head("02", "多图批量检测", f"一次选择多张图片，逐张输出带框结果与 JSON 报告（界面单次最多 {MAX_BATCH_UI} 张）"))
                    batch_files = gr.Files(
                        file_count="multiple", file_types=["image"], type="filepath",
                        label="选择图片（可多选，支持 JPG / PNG / BMP / WEBP）",
                    )
                    with gr.Row():
                        batch_conf = gr.Slider(minimum=0.05, maximum=0.95, value=DEFAULT_CONF, step=0.05, label="置信度阈值 conf")
                        batch_iou = gr.Slider(minimum=0.10, maximum=0.95, value=DEFAULT_IOU, step=0.05, label="NMS IoU 阈值")
                        batch_btn = gr.Button("批量检测", variant="primary", scale=1, elem_id="batch-btn")
                    batch_summary = gr.HTML(batch_idle())
                    batch_gallery = gr.Gallery(
                        label="检测结果预览", value=[], columns=4, height=430,
                        object_fit="contain", allow_preview=True, interactive=False,
                        elem_id="batch-gallery",
                    )
                    batch_table = gr.Dataframe(
                        value=_empty_batch_df(), headers=BATCH_HEADERS,
                        datatype=["str", "str", "number", "number", "number", "str"],
                        interactive=False, label="批量检测汇总", elem_id="batch-table", max_height=300,
                    )
                    batch_download = gr.DownloadButton("下载 JSON 报告", value=None, visible=False, variant="secondary")

                batch_btn.click(
                    run_batch, inputs=[batch_files, batch_conf, batch_iou],
                    outputs=[batch_summary, batch_gallery, batch_table, batch_download],
                    show_progress="minimal",
                )

            # ---------------- 摄像头实时监控 ----------------
            with gr.Tab("摄像头监控", id="camera"):
                gr.HTML(section_head("03", "摄像头实时监控", "每台电脑 / 手机可点下方「我的摄像头」使用自己的摄像头实时检测（浏览器采集，服务端检测）；也可在下方左侧接入服务端摄像头 / RTSP / 本地视频做服务端监控"))
                gr.HTML(
                    value=_client_camera_html(),
                    html_template="${value}",
                    js_on_load=_client_camera_js(),
                    apply_default_css=False,
                    elem_id="client-camera-panel",
                    container=False,
                    preserved_by_key=None,
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, min_width=350, elem_classes=["soft-card"]):
                        gr.HTML(
                            '<div class="cc-sub" style="margin-bottom:2px;"><b style="color:#16202c;">服务端视频源监控</b> · 接入服务端所在电脑的摄像头、RTSP 网络摄像头或本地视频；连续多帧检出烟头自动报警并抓拍（其他设备若也要用各自摄像头，请用上方「我的摄像头」）</div>'
                        )
                        with gr.Row():
                            camera_source = gr.Textbox(
                                value=str(CAMERA_DEFAULT_SOURCE),
                                label="视频源",
                                placeholder="0 / rtsp://user:pass@ip:554/... / D:\\demo.mp4",
                                info="0 = 本机默认摄像头（1、2... 为其他摄像头）；也支持 RTSP / HTTP 地址或本地视频路径",
                                lines=1,
                                scale=5,
                                elem_id="camera-source",
                            )
                            camera_demo_btn = gr.Button(
                                "演示视频", variant="secondary", scale=1, min_width=92,
                                elem_id="camera-demo-btn",
                            )
                        with gr.Row():
                            camera_conf = gr.Slider(
                                minimum=0.05, maximum=0.95, value=DEFAULT_CONF, step=0.05,
                                label="置信度阈值 conf",
                            )
                            camera_alarm_frames = gr.Slider(
                                minimum=1, maximum=10, value=int(CAMERA_ALARM_FRAMES), step=1,
                                label="连续报警帧数",
                            )
                            camera_imgsz = gr.Dropdown(
                                choices=[512, 640, 800],
                                value=CAMERA_IMGSZ if CAMERA_IMGSZ in (512, 640, 800) else 640,
                                label="推理尺寸 imgsz",
                                info="默认 640，小目标更清晰",
                                scale=1,
                            )
                        camera_cooldown = gr.Slider(
                            minimum=0, maximum=60, value=int(CAMERA_ALARM_COOLDOWN), step=1,
                            label="报警冷却（秒）",
                            info="触发一次报警后的最短间隔，避免重复抓拍刷屏",
                        )
                        with gr.Row():
                            camera_start_btn = gr.Button("开始监控", variant="primary", scale=2, elem_id="camera-start-btn")
                            camera_stop_btn = gr.Button("停止监控", variant="secondary", scale=1, elem_id="camera-stop-btn")
                        _notify_html_initial = _notify_panel_html(get_notifier().get_status())
                        _CAMERA_UI_CACHE["notify_html"] = _notify_html_initial
                        with gr.Row():
                            camera_notify_btn = gr.Button(
                                "发送测试通知", variant="secondary", scale=1, elem_id="camera-notify-btn",
                            )
                        camera_notify_html = gr.HTML(_notify_html_initial, elem_id="camera-notify")
                        gr.HTML(
                            '<div class="hint-line"><b>说明：</b>这里的「视频源」是<b>服务端所在电脑</b>的摄像头/视频：填 <code>0</code> 是服务端本机摄像头；海康/大华等网络摄像头填 RTSP 地址，'
                            '如 <code>rtsp://user:pass@192.168.1.64:554/Streaming/Channels/101</code>；'
                            '没有可用摄像头时点「演示视频」载入内置样例；报警抓拍与日志保存在 <code>outputs/camera_events</code>。'
                            '每台电脑/手机想用<b>自己的摄像头</b>，请用上方「我的摄像头」。</div>'
                        )
                        gr.HTML(
                            f'<div class="cam-live-tip">'
                            f'<span class="cam-chip">流畅实时流 <b>{display_host(API_HOST)}:{API_PORT}/api/camera/stream</b></span>'
                            f'<span class="cam-chip">需 Flask API 同时运行（all / api 模式）</span>'
                            f'</div>'
                        )

                    with gr.Column(scale=7, min_width=380):
                        camera_status_html = gr.HTML(
                            render_camera_status(get_camera().get_status(include_events=False)),
                            elem_id="camera-status",
                        )
                        camera_preview = gr.Image(
                            value=placeholder_image("摄像头未启动", "点击「开始监控」接入本机摄像头、RTSP 或视频文件"),
                            type="pil",
                            label="实时画面（检测框 + 报警角标）",
                            height=400,
                            interactive=False,
                            elem_id="camera-preview",
                        )
                        camera_table = gr.Dataframe(
                            value=_camera_events_df([]), headers=CAMERA_EVENT_HEADERS,
                            datatype=["str", "number", "number", "str", "str"],
                            interactive=False, label="报警事件记录（最近 20 条）",
                            elem_id="camera-events", max_height=200,
                        )
                        camera_gallery = gr.Gallery(
                            label="最近报警抓拍", value=[], columns=4, height=200,
                            object_fit="contain", interactive=False, elem_id="camera-gallery",
                        )

                camera_outputs = [camera_preview, camera_status_html, camera_table, camera_gallery, camera_notify_html]
                camera_demo_btn.click(
                    lambda: str(CAMERA_DEMO_VIDEO) if CAMERA_DEMO_VIDEO.exists() else "0",
                    inputs=None, outputs=camera_source, show_progress="hidden",
                )
                camera_start_btn.click(
                    camera_start_ui,
                    inputs=[camera_source, camera_conf, camera_alarm_frames, camera_cooldown, camera_imgsz],
                    outputs=camera_outputs,
                    show_progress="minimal",
                )
                camera_stop_btn.click(
                    camera_stop_ui, inputs=None, outputs=camera_outputs, show_progress="minimal",
                )
                camera_notify_btn.click(
                    notify_test_ui, inputs=None, outputs=camera_notify_html, show_progress="minimal",
                )
                camera_timer = gr.Timer(value=0.25)
                camera_timer.tick(
                    camera_poll_ui, inputs=None, outputs=camera_outputs, show_progress="hidden",
                )

            # ---------------- 模型信息 ----------------
            with gr.Tab("模型与 API", id="model"):
                with gr.Column(elem_classes=["soft-card"]):
                    gr.HTML(render_model_info(info))
                    gr.HTML(section_head("04", "训练曲线与可视化", "左：训练损失与验证指标；右：PR 曲线、混淆矩阵与真实场景预测"))
                    with gr.Row():
                        _plot_component(PROJECT_ROOT / "docs" / "images" / "results.png", "训练曲线（results.png）")
                        _plot_component(PROJECT_ROOT / "docs" / "images" / "BoxPR_curve.png", "PR 曲线（BoxPR_curve.png）")
                    with gr.Row():
                        _plot_component(PROJECT_ROOT / "docs" / "images" / "confusion_matrix.png", "混淆矩阵（confusion_matrix.png）")
                        _plot_component(PROJECT_ROOT / "docs" / "images" / "real_test_predictions.jpg", "真实场景预测（real_test）")
                    gr.HTML(render_api_docs(info))

        gr.HTML(
            '<div class="footer-note"><b>烟头检测子项目</b> · COCO → YOLO 标注转换 · YOLO26n 训练与验证 · Flask JSON API + Gradio WebUI + 摄像头实时监控</div>'
        )

    return demo, theme


def _ssl_kwargs() -> dict:
    """HTTPS 模式下的 Gradio 启动参数（证书齐全时才启用）。"""
    if https_enabled():
        return {
            "ssl_keyfile": str(SSL_KEY_FILE),
            "ssl_certfile": str(SSL_CERT_FILE),
            # 自签证书不被系统信任，跳过 Gradio 启动时的本地自检证书校验
            "ssl_verify": False,
        }
    return {}


def launch_webui(host: str = WEBUI_HOST, port: int = WEBUI_PORT, inbrowser: bool = False):
    info = get_model_info()
    demo, theme = build_demo(info)
    demo.queue(default_concurrency_limit=2)
    allowed = [str(PROJECT_ROOT), str(OUTPUT_DIR), str(SAMPLES_DIR), str(PROJECT_ROOT / "docs")]
    print(f"[Gradio WebUI] {url_scheme()}://{display_host(host)}:{port}")
    return demo.launch(
        server_name=host,
        server_port=port,
        inbrowser=inbrowser,
        show_error=True,
        quiet=False,
        theme=theme,
        css=CUSTOM_CSS,
        allowed_paths=allowed,
        ssr_mode=False,
        footer_links=[],
        max_file_size="32mb",
        **_ssl_kwargs(),
    )


if __name__ == "__main__":
    demo_obj, _theme = build_demo(get_model_info())
    demo_obj.queue(default_concurrency_limit=2).launch(
        server_name=WEBUI_HOST,
        server_port=WEBUI_PORT,
        show_error=True,
        theme=_theme,
        css=CUSTOM_CSS,
        allowed_paths=[str(PROJECT_ROOT)],
        ssr_mode=False,
        footer_links=[],
        max_file_size="32mb",
        **_ssl_kwargs(),
    )
