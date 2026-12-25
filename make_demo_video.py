# -*- coding: utf-8 -*-
"""用 real_test 真实照片生成平滑的摄像头演示视频 assets/camera_demo.mp4。

旧版演示视频只有 4 张静态图硬切（5 fps、0.6 秒/张），观感差且不代表真实视频流；
本脚本把 real_test 中效果较好的真实照片做成 12 fps、带缓慢推近（Ken Burns）的连续画面，
每张停留约 2.2 秒，共约 13 秒，供「摄像头监控」Tab 的「演示视频」按钮使用。

用法：
    python make_demo_video.py
"""
from __future__ import annotations

import glob
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter

from config import CAMERA_DEMO_VIDEO, PROJECT_ROOT

TEST_DIR = PROJECT_ROOT / "dataset" / "images" / "test"
# 选图：草地 2 个、沥青 6 个、泥地 3 个、裂地 9 个、砖地 1 个、水泥地 3 个（均为 real_test 真实场景）
SCENES = ["0000.JPG", "0004.JPG", "0007.JPG", "0009.JPG", "0008.JPG", "0005.JPG"]
W, H, FPS = 960, 540, 12
SECONDS_PER_SCENE = 2.2
ZOOM_END = 1.08


def _compose(im: Image.Image, zoom: float, dx: float, dy: float) -> np.ndarray:
    """模糊放大背景 + 居中清晰方图，按 zoom 缓慢推近。"""
    # 背景：等比铺满 960x540 并高斯模糊
    bg = im.resize((W, H), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(18))
    bg = Image.eval(bg, lambda v: int(v * 0.55))
    # 前景：方图缩放后居中（540 高），带推近与轻微平移
    side = int(H * zoom)
    fg = im.resize((side, side), Image.Resampling.LANCZOS)
    canvas = bg.convert("RGB")
    x = (W - side) // 2 + int(dx)
    y = (H - side) // 2 + int(dy)
    canvas.paste(fg, (x, y))
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def main() -> int:
    frames_per_scene = max(1, round(FPS * SECONDS_PER_SCENE))
    out = Path(CAMERA_DEMO_VIDEO)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    for fourcc in ("avc1", "mp4v"):
        cand = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*fourcc), float(FPS), (W, H))
        if cand.isOpened():
            writer = cand
            print(f"[编码] {fourcc}")
            break
        cand.release()
    if writer is None:
        raise SystemExit("OpenCV 无法创建视频文件")
    total = 0
    for name in SCENES:
        path = TEST_DIR / name
        if not path.exists():
            cand = glob.glob(str(TEST_DIR / "*"))
            if not cand:
                raise SystemExit(f"缺少 real_test 图片: {path}")
            path = Path(cand[0])
        im = Image.open(path).convert("RGB")
        for i in range(frames_per_scene):
            t = i / max(1, frames_per_scene - 1)
            zoom = 1.0 + (ZOOM_END - 1.0) * t
            dx = (t - 0.5) * 10.0
            dy = (0.5 - t) * 6.0
            writer.write(_compose(im, zoom, dx, dy))
            total += 1
    writer.release()
    print(f"[完成] {out} | {W}x{H} @ {FPS}fps | {len(SCENES)} 个场景 | {total} 帧 | {total / FPS:.1f}s | {out.stat().st_size / 1024:.1f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
