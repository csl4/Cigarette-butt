# -*- coding: utf-8 -*-
"""项目统一启动入口。

用法：
    python app.py                         # 同时启动 Flask JSON API(5000) 与 Gradio WebUI(7860)
    python app.py --mode api              # 只启动 Flask JSON API
    python app.py --mode webui            # 只启动 Gradio WebUI
    python app.py --mode all --no-browser # 不自动打开浏览器
"""
from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
from pathlib import Path

from config import API_HOST, API_PORT, WEBUI_HOST, WEBUI_PORT
from detector import get_detector


def _port_in_use(host: str, port: int) -> bool:
    probe = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.6)
        return sock.connect_ex((probe, port)) == 0


def _ensure_free(host: str, port: int, name: str) -> None:
    if _port_in_use(host, port):
        raise SystemExit(
            f"[错误] {name} 端口 {port} 已被占用，请先关闭占用进程，或通过 --{name}-port 指定其他端口。"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="烟头检测系统启动器（Flask + Gradio）")
    parser.add_argument("--mode", choices=["all", "api", "webui"], default="all", help="启动模式，默认 all")
    parser.add_argument("--api-host", default=API_HOST)
    parser.add_argument("--api-port", type=int, default=API_PORT)
    parser.add_argument("--webui-host", default=WEBUI_HOST)
    parser.add_argument("--webui-port", type=int, default=WEBUI_PORT)
    parser.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    args = parser.parse_args()

    # 先加载模型，权重缺失或损坏时第一时间给出明确提示
    try:
        det = get_detector()
        print(f"[模型] 加载成功: {det.weights} | 设备: {det.device} | 输入: {det.imgsz} | 类别: {det.names}")
    except Exception as exc:
        raise SystemExit(f"[错误] 模型加载失败: {exc}\n请确认 models/best.pt 存在，或先运行 python train.py 完成训练。")

    if args.mode in ("all", "api"):
        _ensure_free(args.api_host, args.api_port, "api")
    if args.mode in ("all", "webui"):
        _ensure_free(args.webui_host, args.webui_port, "webui")

    if args.mode == "api":
        from api import app

        print(f"[启动] Flask JSON API -> http://{args.api_host}:{args.api_port}")
        print(f"[启动] 健康检查       -> http://{args.api_host}:{args.api_port}/health")
        try:
            from waitress import serve

            serve(app, host=args.api_host, port=args.api_port, threads=8, ident="cigarette-butt-api")
        except ImportError:
            app.run(host=args.api_host, port=args.api_port, threaded=True, debug=False, use_reloader=False)
        return

    if args.mode == "webui":
        from webui import launch_webui

        print(f"[启动] Gradio WebUI  -> http://{args.webui_host}:{args.webui_port}")
        launch_webui(host=args.webui_host, port=args.webui_port, inbrowser=not args.no_browser)
        return

    # all 模式：Flask(Waitress) 跑在后台线程，Gradio 占用主线程
    from api import app as flask_app
    from webui import launch_webui

    try:
        from waitress import create_server

        server = create_server(flask_app, host=args.api_host, port=args.api_port, threads=8, ident="cigarette-butt-api")
        server_runner = server.run
        server_closer = server.close
    except ImportError:  # 兼容未安装 waitress 的环境
        from werkzeug.serving import make_server

        legacy_server = make_server(args.api_host, args.api_port, flask_app, threaded=True)
        server_runner = legacy_server.serve_forever
        server_closer = legacy_server.shutdown

    api_thread = threading.Thread(target=server_runner, name="flask-api", daemon=True)
    api_thread.start()
    print("=" * 72)
    print(f"[启动] Flask JSON API -> http://{args.api_host}:{args.api_port}")
    print(f"[启动] 健康检查       -> http://{args.api_host}:{args.api_port}/health")
    print(f"[启动] Gradio WebUI  -> http://{args.webui_host}:{args.webui_port}")
    print("[提示] 按 Ctrl+C 停止服务")
    print("=" * 72)
    try:
        time.sleep(0.4)
        launch_webui(host=args.webui_host, port=args.webui_port, inbrowser=not args.no_browser)
    finally:
        try:
            server_closer()
        except Exception:
            pass
        print("[退出] 服务已停止")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[退出] 收到中断信号，服务已停止")
        sys.exit(0)
