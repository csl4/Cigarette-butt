# -*- coding: utf-8 -*-
"""项目全局配置：数据集、模型权重、训练与部署端口。"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# 数据与代码来源（按实验环境默认值，可用环境变量覆盖）
# ---------------------------------------------------------------------------
DEFAULT_DATASET_ROOT = Path(
    r"E:\582104430\计算机视觉\05-拓展\项目实战\参考数据集\烟头检测数据集"
)
DEFAULT_YOLO26_REPO = Path(r"E:\582104430\计算机视觉\04-代码\02_目标检测\04_yolo26-master")

DATASET_ROOT = Path(os.getenv("CIG_BUTT_DATASET_ROOT", str(DEFAULT_DATASET_ROOT)))
YOLO26_REPO = Path(os.getenv("YOLO26_REPO", str(DEFAULT_YOLO26_REPO)))

PROCESSED_DATASET_DIR = PROJECT_ROOT / "dataset"
DATA_YAML = PROCESSED_DATASET_DIR / "cig_butt.yaml"

# ---------------------------------------------------------------------------
# 模型与推理
# ---------------------------------------------------------------------------
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(PROJECT_ROOT / "models" / "best.pt")))
MODEL_NAME = "YOLO26n"
CLASS_NAMES = {0: "cig_butt"}
CLASS_NAMES_CN = {0: "烟头"}
DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.45
DEFAULT_IMGSZ = 512
DEFAULT_DEVICE = os.getenv("YOLO_DEVICE", "auto")  # auto / cuda:0 / cpu

# 标注/检测框统一配色（BGR 与十六进制，危险目标用红色）
BOX_COLOR_BGR = (46, 46, 230)
BOX_COLOR_HEX = "#E62E2E"

# ---------------------------------------------------------------------------
# 服务端口
# ---------------------------------------------------------------------------
# 默认监听所有网卡（0.0.0.0）：`python app.py` 启动后局域网内其他电脑/手机即可访问；
# 只想本机访问时用环境变量覆盖，如 API_HOST=127.0.0.1 WEBUI_HOST=127.0.0.1。
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "5000"))
WEBUI_HOST = os.getenv("WEBUI_HOST", "0.0.0.0")
WEBUI_PORT = int(os.getenv("WEBUI_PORT", "7860"))

_UNSPECIFIED_HOSTS = ("0.0.0.0", "::", "", "localhost")
_LAN_IP_CACHE: dict[str, str] = {}


def _lan_ip_via_windows_api() -> str:
    """用 iphlpapi.GetAdaptersInfo（纯 ctypes，不依赖系统语言/外部进程）找有默认网关的网卡 IPv4。"""
    try:
        import ctypes
        from ctypes import wintypes

        class IP_ADDR_STRING(ctypes.Structure):
            pass

        IP_ADDR_STRING._fields_ = [
            ("Next", ctypes.POINTER(IP_ADDR_STRING)),
            ("IpAddress", ctypes.c_char * 16),
            ("IpMask", ctypes.c_char * 16),
            ("Context", wintypes.DWORD),
        ]

        class IP_ADAPTER_INFO(ctypes.Structure):
            pass

        IP_ADAPTER_INFO._fields_ = [
            ("Next", ctypes.POINTER(IP_ADAPTER_INFO)),
            ("ComboIndex", wintypes.DWORD),
            ("AdapterName", ctypes.c_char * 260),
            ("Description", ctypes.c_char * 132),
            ("AddressLength", wintypes.UINT),
            ("Address", ctypes.c_ubyte * 8),
            ("Index", wintypes.DWORD),
            ("Type", wintypes.UINT),
            ("DhcpEnabled", wintypes.UINT),
            ("CurrentIpAddress", ctypes.POINTER(IP_ADDR_STRING)),
            ("IpAddressList", IP_ADDR_STRING),
            ("GatewayList", IP_ADDR_STRING),
            ("DhcpServer", IP_ADDR_STRING),
            ("HaveWins", wintypes.BOOL),
            ("PrimaryWinsServer", IP_ADDR_STRING),
            ("SecondaryWinsServer", IP_ADDR_STRING),
            ("LeaseObtained", ctypes.c_longlong),
            ("LeaseExpires", ctypes.c_longlong),
        ]

        iphlpapi = ctypes.windll.iphlpapi
        size = wintypes.ULONG(0)
        ret = iphlpapi.GetAdaptersInfo(None, ctypes.byref(size))
        if ret not in (0, 111):  # 111 = ERROR_BUFFER_OVERFLOW
            return ""
        if size.value == 0:
            size.value = 8192
        buf = ctypes.create_string_buffer(size.value)
        ret = iphlpapi.GetAdaptersInfo(ctypes.cast(buf, ctypes.POINTER(IP_ADAPTER_INFO)), ctypes.byref(size))
        if ret != 0:
            return ""
        node = ctypes.cast(buf, ctypes.POINTER(IP_ADAPTER_INFO))
        candidates = []
        while node:
            info = node.contents
            ip = info.IpAddressList.IpAddress.decode("ascii", "ignore").strip()
            gw = info.GatewayList.IpAddress.decode("ascii", "ignore").strip()
            if ip and gw and gw != "0.0.0.0" and not ip.startswith("127.") and not ip.startswith("169.254."):
                candidates.append(ip)
            node = info.Next
        # 优先常见家用/办公网段 192.168.x.x
        for pref in ("192.168.", "10.", "172."):
            for c in candidates:
                if c.startswith(pref):
                    return c
        return candidates[0] if candidates else ""
    except Exception:
        return ""


def detect_lan_ip() -> str:
    """探测本机局域网 IPv4（有默认网关且已连接的网卡），仅用于展示可访问地址；失败返回空串。"""
    if "ip" in _LAN_IP_CACHE:
        return _LAN_IP_CACHE["ip"]
    ip = _lan_ip_via_windows_api()
    if not ip:
        try:
            import subprocess

            cmd = (
                "Get-NetIPConfiguration | Where-Object { $_.IPv4DefaultGateway -ne $null "
                "-and $_.NetAdapter.Status -eq 'Up' } | ForEach-Object { $_.IPv4Address.IPAddress } "
                "| Select-Object -First 1"
            )
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", cmd],
                capture_output=True, text=True, timeout=8, errors="ignore",
            )
            out = (proc.stdout or "").strip()
            ip = out.splitlines()[0].strip() if out else ""
        except Exception:
            ip = ""
    if not ip or ip.startswith("127.") or ":" in ip:
        ip = ""
    _LAN_IP_CACHE["ip"] = ip
    return ip


def display_host(host: str) -> str:
    """把监听地址换算为对外展示/可访问的地址：0.0.0.0 等通配地址替换为本机局域网 IP。"""
    if host in _UNSPECIFIED_HOSTS:
        return detect_lan_ip() or "127.0.0.1"
    return host

OUTPUT_DIR = PROJECT_ROOT / "outputs"
SAMPLES_DIR = PROJECT_ROOT / "assets" / "samples"
MODEL_INFO_FILE = PROJECT_ROOT / "models" / "model_info.json"

# ---------------------------------------------------------------------------
# 摄像头 / 视频流实时监控
# ---------------------------------------------------------------------------
# 视频源：0/1 表示本机摄像头编号；也可填 rtsp://...、rtmp://...、http://...（MJPEG）
# 或本地视频文件路径（如 D:\demo.mp4）
CAMERA_DEFAULT_SOURCE = os.getenv("CAMERA_SOURCE", "0")
CAMERA_DEFAULT_CONF = float(os.getenv("CAMERA_CONF", str(DEFAULT_CONF)))
CAMERA_IMGSZ = int(os.getenv("CAMERA_IMGSZ", "640"))  # 摄像头/视频流推理输入尺寸（小目标在 640 下更清晰）
CAMERA_ALARM_FRAMES = int(os.getenv("CAMERA_ALARM_FRAMES", "3"))          # 连续多少帧检出后报警
CAMERA_ALARM_COOLDOWN = float(os.getenv("CAMERA_ALARM_COOLDOWN", "10"))   # 报警最短间隔（秒）
CAMERA_RECONNECT_DELAY = float(os.getenv("CAMERA_RECONNECT_DELAY", "2.0"))  # 断线重连间隔（秒）
CAMERA_JPEG_QUALITY = int(os.getenv("CAMERA_JPEG_QUALITY", "88"))
CAMERA_EVENT_DIR = OUTPUT_DIR / "camera_events"
CAMERA_DEMO_VIDEO = PROJECT_ROOT / "assets" / "camera_demo.mp4"  # 无摄像头时的一键演示视频

# ---------------------------------------------------------------------------
# 报警通知（邮件 / 短信）
# ---------------------------------------------------------------------------
# 配置文件默认读取项目根目录 notify_config.json（可从 notify_config.example.json 复制），
# 也可用环境变量覆盖（NOTIFY_ENABLED、SMTP_HOST、SMS_PROVIDER 等，详见 notify.py）。
NOTIFY_CONFIG_FILE = Path(os.getenv("NOTIFY_CONFIG_FILE", str(PROJECT_ROOT / "notify_config.json")))
NOTIFY_SAMPLE_CONFIG_FILE = PROJECT_ROOT / "notify_config.example.json"

# ---------------------------------------------------------------------------
# HTTPS（可选，用于局域网网页调用摄像头 getUserMedia）
# ---------------------------------------------------------------------------
# 浏览器只允许 localhost 或 HTTPS 页面调用摄像头。运行 `python make_cert.py` 会在 certs/ 下
# 生成包含本机 IP 的临时证书（fullchain.crt + server.key）；检测到这两个文件存在时，
# Flask API 与 Gradio WebUI 自动改用 HTTPS（也可用环境变量指定其他证书，APP_HTTPS=0 关闭）。
SSL_CERT_FILE = Path(os.getenv("WEBUI_SSL_CERT", str(PROJECT_ROOT / "certs" / "fullchain.crt")))
SSL_KEY_FILE = Path(os.getenv("WEBUI_SSL_KEY", str(PROJECT_ROOT / "certs" / "server.key")))
HTTPS_DISABLED = os.getenv("APP_HTTPS", "1").strip().lower() in ("0", "false", "no", "off")


def https_enabled() -> bool:
    """证书齐全且未被 APP_HTTPS=0 关闭时启用 HTTPS。"""
    return (not HTTPS_DISABLED) and SSL_CERT_FILE.is_file() and SSL_KEY_FILE.is_file()


def url_scheme() -> str:
    return "https" if https_enabled() else "http"
