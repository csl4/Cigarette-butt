# -*- coding: utf-8 -*-
"""项目统一启动入口。

默认监听 0.0.0.0：`python app.py` 启动后，本机与同一局域网内的其他电脑/手机都能访问
（WebUI http://<本机局域网IP>:7860，API http://<本机局域网IP>:5000）。

用法：
    python app.py                         # 同时启动 Flask JSON API(5000) 与 Gradio WebUI(7860)
    python app.py --mode api              # 只启动 Flask JSON API
    python app.py --mode webui            # 只启动 Gradio WebUI
    python app.py --mode all --no-browser # 不自动打开浏览器
    python app.py --api-host 127.0.0.1 --webui-host 127.0.0.1   # 仅本机访问
"""
from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
from pathlib import Path

from config import (
    API_HOST,
    API_PORT,
    SSL_CERT_FILE,
    SSL_KEY_FILE,
    WEBUI_HOST,
    WEBUI_PORT,
    display_host,
    https_enabled,
    url_scheme,
)
from detector import get_detector


def _access_line(label: str, host: str, port: int, path: str = "") -> str:
    """生成启动日志里的访问地址：监听通配地址时给出局域网地址并附本机地址。"""
    scheme = url_scheme()
    shown = display_host(host)
    if host in ("0.0.0.0", "::", ""):
        return (
            f"[启动] {label} -> {scheme}://{shown}:{port}{path}   "
            f"（局域网可访问；本机也可用 {scheme}://127.0.0.1:{port}{path}）"
        )
    return f"[启动] {label} -> {scheme}://{shown}:{port}{path}"


def _print_https_tip() -> None:
    if https_enabled():
        print(f"[HTTPS] 已启用临时证书: {SSL_CERT_FILE}")
        print("[HTTPS] 浏览器首次访问会提示「不安全」，点「高级 -> 继续前往」即可正常使用摄像头")


def _make_api_server(flask_app, host: str, port: int):
    """创建 Flask API 服务器，返回 (runner, closer)。

    Waitress 不支持 TLS，因此在 HTTPS 模式下改用 werkzeug 的多线程 TLS 服务器；
    普通 HTTP 模式仍优先使用 Waitress。
    """
    if https_enabled():
        from werkzeug.serving import make_server

        srv = make_server(host, port, flask_app, threaded=True,
                          ssl_context=(str(SSL_CERT_FILE), str(SSL_KEY_FILE)))
        return srv.serve_forever, srv.shutdown
    try:
        from waitress import create_server

        srv = create_server(flask_app, host=host, port=port, threads=8, ident="cigarette-butt-api")
        return srv.run, srv.close
    except ImportError:  # 兼容未安装 waitress 的环境
        from werkzeug.serving import make_server

        srv = make_server(host, port, flask_app, threaded=True)
        return srv.serve_forever, srv.shutdown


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

        print(_access_line("Flask JSON API", args.api_host, args.api_port))
        print(_access_line("健康检查      ", args.api_host, args.api_port, "/health"))
        _print_https_tip()
        server_runner, server_closer = _make_api_server(app, args.api_host, args.api_port)
        try:
            server_runner()
        finally:
            try:
                server_closer()
            except Exception:
                pass
        return

    if args.mode == "webui":
        from webui import launch_webui

        print(_access_line("Gradio WebUI ", args.webui_host, args.webui_port))
        launch_webui(host=args.webui_host, port=args.webui_port, inbrowser=not args.no_browser)
        return

    # all 模式：Flask API 跑在后台线程，Gradio 占用主线程
    from api import app as flask_app
    from webui import launch_webui

    server_runner, server_closer = _make_api_server(flask_app, args.api_host, args.api_port)
    api_thread = threading.Thread(target=server_runner, name="flask-api", daemon=True)
    api_thread.start()
    print("=" * 72)
    print(_access_line("Flask JSON API", args.api_host, args.api_port))
    print(_access_line("健康检查      ", args.api_host, args.api_port, "/health"))
    print(_access_line("Gradio WebUI ", args.webui_host, args.webui_port))
    _print_https_tip()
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
