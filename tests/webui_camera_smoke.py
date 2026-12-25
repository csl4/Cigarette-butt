# -*- coding: utf-8 -*-
"""摄像头监控 Tab 浏览器冒烟测试（Playwright + Edge，无头）。

前置：已启动服务（python app.py --mode all --no-browser），默认 http://127.0.0.1:7860；
可用环境变量 WEBUI_URL 指定其它地址（如 http://127.0.0.1:7861/）。

测试流程：
1. 打开 WebUI，切到「摄像头监控」Tab
2. 点击「载入演示视频」→ 视频源填入 assets/camera_demo.mp4
3. 点击「开始监控」→ 等待实时画面、报警状态卡、报警事件与抓拍出现
4. 截图 docs/images/webui_camera.png
5. 检查「报警通知」面板与「发送测试通知」按钮（点击后出现结果提示）
6. 点击「停止监控」→ 确认状态恢复为已停止

运行：
    python tests/webui_camera_smoke.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SHOT_DIR = PROJECT_ROOT / "docs" / "images"
EDGE_DEFAULT = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
EDGE_ALT = r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"
URL = os.getenv("WEBUI_URL", "http://127.0.0.1:7860/")


def _edge_path() -> str:
    for p in (EDGE_DEFAULT, EDGE_ALT):
        if Path(p).exists():
            return p
    raise SystemExit("未找到 Microsoft Edge，可把 EDGE_DEFAULT 改为本机浏览器路径")


def main() -> int:
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=_edge_path(), headless=True, args=["--no-sandbox", "--disable-gpu"]
        )
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text[:200]}") if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(f"pageerror: {str(e)[:200]}"))

        page.goto(URL, wait_until="networkidle", timeout=90000)
        page.wait_for_timeout(1200)

        print("[1/6] 切换到摄像头监控 Tab")
        page.get_by_role("tab", name="摄像头监控").click()
        page.wait_for_selector("#camera-demo-btn", timeout=20000)
        page.wait_for_timeout(500)

        print("[2/6] 载入演示视频")
        page.locator("#camera-demo-btn").click()
        page.wait_for_function(
            """() => { const el = document.querySelector('#camera-source textarea, #camera-source input');
                       return el && el.value && el.value.endsWith('camera_demo.mp4'); }""",
            timeout=15000,
        )
        source_value = page.locator("#camera-source textarea, #camera-source input").first.input_value()
        print("      视频源:", source_value)

        print("[3/6] 开始监控并等待实时画面与报警")
        page.get_by_role("button", name="开始监控").click()
        page.wait_for_function(
            """() => { const el = document.querySelector('#camera-status .result-title');
                       return el && (el.innerText.includes('实时监控中') || el.innerText.includes('检测到烟头')); }""",
            timeout=30000,
        )
        page.wait_for_function(
            """() => { const imgs = document.querySelectorAll('#camera-preview img');
                       const rows = document.querySelectorAll('#camera-events tbody tr');
                       const gal = document.querySelectorAll('#camera-gallery img');
                       return imgs.length > 0 && (rows.length >= 1 || gal.length >= 1); }""",
            timeout=30000,
        )
        page.wait_for_timeout(1200)
        status_title = page.locator("#camera-status .result-title").first.inner_text()
        status_desc = page.locator("#camera-status .result-desc").first.inner_text()
        meta_text = " | ".join(page.locator("#camera-status .meta-item").all_inner_texts())
        rows = page.locator("#camera-events tbody tr")
        gallery_imgs = page.locator("#camera-gallery img").count()
        preview_imgs = page.locator("#camera-preview img").count()
        print("      状态标题:", status_title)
        print("      状态说明:", status_desc[:110])
        print("      统计条:", meta_text.replace("\n", " ")[:300])
        print("      预览图:", preview_imgs, "报警事件表行:", rows.count(), "抓拍图:", gallery_imgs)
        assert rows.count() >= 1, "报警事件表应至少出现 1 条记录"
        assert gallery_imgs >= 1, "报警抓拍画廊应至少出现 1 张图"

        print("[4/6] 截图 docs/images/webui_camera.png")
        page.locator("#camera-notify").scroll_into_view_if_needed()
        page.wait_for_timeout(400)
        page.screenshot(path=str(SHOT_DIR / "webui_camera.png"), full_page=True)

        print("[5/6] 检查报警通知面板与测试通知按钮")
        notify_text = page.locator("#camera-notify").inner_text()
        print("      通知面板:", notify_text.replace("\n", " | ")[:220])
        assert "报警通知" in notify_text, "摄像头页应显示报警通知面板"
        page.locator("#camera-notify-btn").click()
        page.wait_for_function(
            """() => { const el = document.querySelector('#camera-notify .notify-flash');
                       return el && el.innerText.length > 0; }""",
            timeout=20000,
        )
        page.wait_for_timeout(1200)  # 超过两轮轮询，确认提示不会被立即刷掉
        flash_text = page.locator("#camera-notify .notify-flash").first.inner_text()
        print("      测试通知提示:", flash_text[:160])
        assert page.locator("#camera-notify .notify-flash").count() >= 1, "点击测试通知后应出现结果提示"

        print("[6/6] 停止监控")
        page.get_by_role("button", name="停止监控").click()
        page.wait_for_function(
            """() => { const el = document.querySelector('#camera-status .result-title');
                       return el && el.innerText.includes('监控已停止'); }""",
            timeout=20000,
        )
        page.wait_for_timeout(800)
        print("      停止后状态:", page.locator("#camera-status .result-title").first.inner_text())

        browser.close()

    if errors:
        print("[警告] 浏览器控制台错误:")
        for e in errors[:8]:
            print("   ", e)
    else:
        print("[通过] 浏览器控制台无 error")
    print("[完成] 摄像头监控 Tab 冒烟测试通过")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
