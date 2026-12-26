# -*- coding: utf-8 -*-
"""「我的摄像头」面板浏览器冒烟测试（Playwright + Edge，虚拟摄像头）。

用 Chromium 虚拟摄像头（--use-file-for-fake-video-capture）播放由 assets/samples 样例图合成的 Y4M 视频，
模拟“访问者本机摄像头里出现烟头”：
1. 打开 WebUI，切到「摄像头监控」Tab，确认「我的摄像头」面板存在且初始为未开启
2. 点击「开启我的摄像头」→ 浏览器采集虚拟摄像头画面 → 前端逐帧 POST /api/detect
3. 等待处理帧数、检出数、连续帧与报警次数增长，页面出现报警提示
4. 校验服务端已收到 /api/camera/client-alarm 报警（/api/camera/events 中 source_type=client_browser）
5. 截图 docs/images/webui_client_camera.png
6. 点击「停止」→ 状态恢复为已停止

前置：已启动服务（python app.py --mode all --no-browser），默认 WebUI http://127.0.0.1:7860；
可用环境变量 WEBUI_URL 指定 WebUI 地址，API_URL 指定 Flask API 地址（默认 http://127.0.0.1:5000）。

运行：
    python tests/webui_client_camera_smoke.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import requests
import urllib3
from playwright.sync_api import sync_playwright

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# 自签 HTTPS 模式下 requests 默认会校验证书，这里统一跳过（本地冒烟测试）
VERIFY = False

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SHOT_DIR = PROJECT_ROOT / "docs" / "images"
EDGE_DEFAULT = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
EDGE_ALT = r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"
URL = os.getenv("WEBUI_URL", "http://127.0.0.1:7860/")
API_URL = os.getenv("API_URL", "http://127.0.0.1:5000").rstrip("/")


def _edge_path() -> str:
    for p in (EDGE_DEFAULT, EDGE_ALT):
        if Path(p).exists():
            return p
    raise SystemExit("未找到 Microsoft Edge，可把 EDGE_DEFAULT 改为本机浏览器路径")


def _make_fake_y4m(path: Path, frames: int = 80, size: tuple[int, int] = (1280, 720)) -> Path:
    """把样例图（含烟头）转成 Chromium 虚拟摄像头可播放的 Y4M 文件（循环帧）。"""
    samples = sorted((PROJECT_ROOT / "assets" / "samples").glob("sample_*.jpg")) or sorted(
        (PROJECT_ROOT / "assets" / "samples").glob("*.jpg")
    )
    if not samples:
        raise SystemExit("缺少 assets/samples 样例图，无法合成虚拟摄像头视频")
    im = cv2.imdecode(np.fromfile(str(samples[0]), dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise SystemExit(f"无法读取样例图: {samples[0]}")
    im = cv2.resize(im, size)
    yuv = cv2.cvtColor(im, cv2.COLOR_BGR2YUV_I420).tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(f"YUV4MPEG2 W{size[0]} H{size[1]} F10:1 Ip A1:1 C420jpeg\n".encode("ascii"))
        for _ in range(frames):
            fh.write(b"FRAME\n")
            fh.write(yuv)
    return path


def main() -> int:
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    y4m = _make_fake_y4m(PROJECT_ROOT / "outputs" / "_smoke_fake_camera.y4m")
    errors: list[str] = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=_edge_path(),
                headless=True,
                args=[
                    "--no-sandbox",
                    "--disable-gpu",
                    "--autoplay-policy=no-user-gesture-required",
                    "--use-fake-ui-for-media-stream",
                    "--use-fake-device-for-media-stream",
                    f"--use-file-for-fake-video-capture={y4m}",
                ],
            )
            page = browser.new_page(viewport={"width": 1440, "height": 1000}, ignore_https_errors=True)
            page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text[:200]}") if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(f"pageerror: {str(e)[:200]}"))

            page.goto(URL, wait_until="networkidle", timeout=90000)
            page.wait_for_timeout(1200)

            print("[1/6] 切换到摄像头监控 Tab，检查「我的摄像头」面板")
            page.get_by_role("tab", name="摄像头监控").click()
            page.wait_for_selector("#cc-start", timeout=20000)
            page.wait_for_timeout(500)
            card_text = page.locator("#cc-card").inner_text()
            assert "我的摄像头" in card_text, "应显示「我的摄像头」面板"
            badge0 = page.locator("#cc-badge").inner_text()
            print("      初始状态徽标:", badge0)
            assert "未开启" in badge0, "初始应为未开启"

            print("[2/6] 点击「开启我的摄像头」（虚拟摄像头播放烟头样例）")
            page.locator("#cc-start").click()
            page.wait_for_function(
                """() => { const el = document.querySelector('#cc-badge');
                           return el && el.innerText.includes('运行中'); }""",
                timeout=20000,
            )
            print("      徽标:", page.locator("#cc-badge").inner_text())

            print("[3/6] 等待逐帧检测与连续帧报警")
            page.wait_for_function(
                """() => { const f = document.querySelector('#cc-frames');
                           const a = document.querySelector('#cc-alarms');
                           const c = document.querySelector('#cc-count');
                           return f && parseInt(f.innerText || '0', 10) >= 4
                               && c && parseInt(c.innerText || '0', 10) >= 1
                               && a && parseInt(a.innerText || '0', 10) >= 1; }""",
                timeout=60000,
            )
            page.wait_for_timeout(1500)
            frames = page.locator("#cc-frames").inner_text()
            fps = page.locator("#cc-fps").inner_text()
            count = page.locator("#cc-count").inner_text()
            conf = page.locator("#cc-conf-max").inner_text()
            alarms = page.locator("#cc-alarms").inner_text()
            msg_text = page.locator("#cc-msg").inner_text()
            print(f"      帧数={frames} FPS={fps} 当前检出={count} 置信度={conf} 报警次数={alarms}")
            print("      提示信息:", msg_text[:140])
            assert int(alarms) >= 1, "连续检出应触发页面报警"
            assert "报警" in msg_text or "上报" in msg_text, "应提示报警上报结果"

            print("[4/6] 校验服务端已收到浏览器端报警")
            time.sleep(0.6)
            ev_body = requests.get(f"{API_URL}/api/camera/events?limit=10", timeout=10, verify=VERIFY).json()
            events = ev_body.get("data", {}).get("events", []) if ev_body.get("success") else []
            client_events = [e for e in events if e.get("source_type") == "client_browser"]
            assert client_events, f"服务端应出现 client_browser 报警事件，实际: {[e.get('source_type') for e in events]}"
            ev = client_events[0]
            print("      事件:", ev.get("event_id"), "| 来源:", ev.get("source"), "| 客户端:", ev.get("client"),
                  "| count:", ev.get("count"), "| 抓拍:", ev.get("snapshot"))
            assert "snapshot_url" in ev, "事件应带抓拍 URL"
            snap = requests.get(ev["snapshot_url"], timeout=10, verify=VERIFY)
            assert snap.status_code == 200 and snap.content[:2] == b"\xff\xd8", "报警抓拍图应可访问（JPEG）"
            st = requests.get(f"{API_URL}/api/camera/status", timeout=10, verify=VERIFY).json()["data"]
            print("      服务端 client_alarm_count:", st.get("client_alarm_count"))
            assert int(st.get("client_alarm_count", 0)) >= 1

            print("[5/6] 截图 docs/images/webui_client_camera.png")
            page.locator("#cc-card").scroll_into_view_if_needed()
            page.wait_for_timeout(500)
            page.screenshot(path=str(SHOT_DIR / "webui_client_camera.png"), full_page=True)

            print("[6/6] 点击「停止」")
            page.locator("#cc-stop").click()
            page.wait_for_function(
                """() => { const b = document.querySelector('#cc-badge');
                           const s = document.querySelector('#cc-start');
                           return b && b.innerText.includes('已停止') && s && !s.disabled; }""",
                timeout=15000,
            )
            print("      停止后徽标:", page.locator("#cc-badge").inner_text())
            browser.close()
    finally:
        try:
            y4m.unlink(missing_ok=True)
        except Exception:
            pass

    if errors:
        print("[警告] 浏览器控制台错误:")
        for e in errors[:8]:
            print("   ", e)
    else:
        print("[通过] 浏览器控制台无 error")
    print("[完成]「我的摄像头」浏览器冒烟测试通过")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
