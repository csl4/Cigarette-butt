# -*- coding: utf-8 -*-
"""WebUI 浏览器冒烟测试（Playwright + 本机 Edge，无头模式）。

前置：WebUI 已启动（python app.py --mode all 或 --mode webui），默认地址 http://127.0.0.1:7860。
用法：
    python tests/webui_smoke.py
    python tests/webui_smoke.py --url http://127.0.0.1:7860 --no-batch
依赖（仅开发验证使用，非运行必需）：
    pip install playwright
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EDGE_DEFAULT = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def _wait_result(page, timeout: int = 60000) -> None:
    page.wait_for_function(
        "() => { const el = document.querySelector('.result-title'); return el && /检测到|未检测到/.test(el.innerText || ''); }",
        timeout=timeout,
    )
    page.wait_for_timeout(1800)


def main() -> int:
    parser = argparse.ArgumentParser(description="烟头检测 WebUI 浏览器冒烟测试")
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    parser.add_argument("--edge", default=EDGE_DEFAULT)
    parser.add_argument("--screenshot-dir", default=str(PROJECT_ROOT / "docs" / "images"))
    parser.add_argument("--no-batch", action="store_true", help="跳过批量检测上传流程")
    parser.add_argument("--headed", action="store_true", help="显示浏览器窗口（调试用）")
    args = parser.parse_args()

    shot_dir = Path(args.screenshot_dir)
    shot_dir.mkdir(parents=True, exist_ok=True)
    console_errors: list[str] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.edge, headless=not args.headed, args=["--no-sandbox", "--disable-gpu"])
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
        page.on("console", lambda m: console_errors.append(f"{m.type}: {m.text[:200]}") if m.type == "error" else None)
        page.on("pageerror", lambda e: console_errors.append(f"PAGEERROR: {str(e)[:300]}"))

        print(f"[1/4] 打开首页: {args.url}")
        page.goto(args.url, wait_until="networkidle", timeout=90000)
        page.wait_for_selector("#hero", timeout=30000)
        page.wait_for_selector("#sample-examples button.gallery-item", timeout=30000)
        page.wait_for_timeout(2500)
        title = page.title()
        assert "烟头" in title, f"页面标题异常: {title}"
        assert page.locator("#hero h1").first.inner_text().strip(), "Hero 标题未渲染"
        page.screenshot(path=str(shot_dir / "webui_home.png"), full_page=True)
        print(f"      标题: {title}")

        print("[2/4] 单图检测：点击真实样例")
        page.locator("#sample-examples button.gallery-item").first.click()
        _wait_result(page, timeout=90000)
        summary = page.locator(".result-card").first.inner_text().replace("\n", " | ")
        out_imgs = page.locator("#output-image img").count()
        assert out_imgs >= 1, "检测结果图未显示"
        assert "检测到" in summary or "未检测到" in summary, f"预警卡内容异常: {summary}"
        page.screenshot(path=str(shot_dir / "webui_single.png"), full_page=True)
        print(f"      预警卡: {summary[:120]}")
        print(f"      结果图数量: {out_imgs}")

        if not args.no_batch:
            print("[3/4] 批量检测：上传 3 张真实样例")
            page.get_by_role("tab", name="批量检测").click()
            page.wait_for_timeout(900)
            sample_names = ["sample_01_lawn.jpg", "sample_02_curb.jpg", "sample_03_asphalt.jpg"]
            files = [str(PROJECT_ROOT / "assets" / "samples" / n) for n in sample_names]
            file_inputs = page.locator('input[type="file"]')
            target = None
            for i in range(file_inputs.count()):
                inp = file_inputs.nth(i)
                # 批量文件输入带 multiple 属性
                if inp.get_attribute("multiple") is not None:
                    target = inp
                    break
            if target is None:
                raise AssertionError("未找到批量上传的 multiple file input")
            target.set_input_files(files)
            page.wait_for_timeout(1800)
            page.locator("button#batch-btn, #batch-btn button").first.click()
            page.wait_for_function(
                "() => { const el = document.querySelector('.batch-stat strong'); return el && el.innerText.trim() === '3'; }",
                timeout=120000,
            )
            page.wait_for_timeout(2200)
            gallery_imgs = page.locator("#batch-gallery img").count()
            assert gallery_imgs >= 3, f"批量结果画廊图片不足: {gallery_imgs}"
            download_btn = page.get_by_text("下载 JSON 报告", exact=True)
            assert download_btn.count() >= 1 and download_btn.first.is_visible(), "批量报告下载按钮未显示"
            stat_text = page.locator(".batch-summary").first.inner_text().replace("\n", " | ")
            page.screenshot(path=str(shot_dir / "webui_batch.png"), full_page=True)
            print(f"      批量汇总: {stat_text}")
            print(f"      画廊图片数量: {gallery_imgs}")
        else:
            print("[3/4] 已跳过批量检测")

        print("[4/4] 模型与 API 页")
        page.get_by_role("tab", name="模型与 API").click()
        page.wait_for_timeout(2500)
        info_cards = page.locator(".info-card").count()
        assert info_cards >= 6, f"指标卡数量异常: {info_cards}"
        page.screenshot(path=str(shot_dir / "webui_model.png"), full_page=True)
        print(f"      指标卡数量: {info_cards}")

        if console_errors:
            print("[警告] 浏览器控制台错误:")
            for e in console_errors[:10]:
                print("   ", e)
        else:
            print("[通过] 浏览器控制台无 error")
        browser.close()

    print("[完成] WebUI 冒烟测试通过，截图已更新到", shot_dir)
    return 1 if console_errors else 0


if __name__ == "__main__":
    sys.exit(main())
