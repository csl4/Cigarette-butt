# -*- coding: utf-8 -*-
"""Flask JSON API 自动化测试（使用 Flask test_client，无需先手动启动服务）。

运行：
    python -m unittest tests.test_api -v
"""
from __future__ import annotations

import base64
import io
import sys
import unittest
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api import app  # noqa: E402
from config import OUTPUT_DIR, SAMPLES_DIR  # noqa: E402


def _sample_path() -> Path:
    for name in ("sample_01_lawn.jpg", "0000.JPG"):
        p = SAMPLES_DIR / name
        if p.exists():
            return p
    files = sorted(SAMPLES_DIR.glob("*"))
    if not files:
        raise unittest.SkipTest("缺少样例图片")
    return files[0]


class ApiTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()
        cls.sample = _sample_path()

    def _post_image(self, path: Path | None = None, **data):
        path = path or self.sample
        with open(path, "rb") as fh:
            payload = {"image": (io.BytesIO(fh.read()), path.name)}
        form = {k: str(v) for k, v in data.items()}
        return self.client.post("/api/detect", data={**form, **payload}, content_type="multipart/form-data")

    def test_01_root_lists_endpoints(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertIn("endpoints", body)
        self.assertIn("POST /api/detect", body["endpoints"])

    def test_02_health(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["success"])
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["model"]["weights_exists"])

    def test_03_model_info(self):
        resp = self.client.get("/api/model")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["success"])
        self.assertEqual(body["data"]["classes"]["0"], "cig_butt")

    def test_04_detect_multipart_default(self):
        resp = self._post_image(conf=0.25)
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["success"])
        self.assertGreaterEqual(body["count"], 1, "样例图应至少检测到 1 个烟头")
        self.assertTrue(body["detected"])
        self.assertTrue(body["annotated_image"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(body["image_size"], {"width": 512, "height": 512})
        det = body["detections"][0]
        for key in ("id", "class_id", "class_name", "class_name_cn", "confidence", "bbox_xyxy", "bbox_xywh_norm", "area_ratio"):
            self.assertIn(key, det)
        self.assertEqual(det["class_name"], "cig_butt")
        self.assertEqual(det["class_name_cn"], "烟头")
        self.assertEqual(len(det["bbox_xyxy"]), 4)
        x1, y1, x2, y2 = det["bbox_xyxy"]
        self.assertTrue(0 <= x1 < x2 <= 512)
        self.assertTrue(0 <= y1 < y2 <= 512)
        self.assertGreater(body["inference_ms"], 0)
        self.assertGreater(body["total_ms"], 0)

    def test_05_detect_save_output(self):
        resp = self._post_image(conf=0.25, save=1, return_image=0)
        body = resp.get_json()
        self.assertEqual(resp.status_code, 200)
        self.assertIsNone(body["annotated_image"])
        self.assertTrue(body["annotated_url"])
        fname = body["annotated_url"].rsplit("/", 1)[-1]
        out_file = OUTPUT_DIR / fname
        self.assertTrue(out_file.exists())
        with Image.open(out_file) as im:
            self.assertEqual(im.size, (512, 512))
        out_file.unlink(missing_ok=True)

    def test_06_detect_base64(self):
        b64 = base64.b64encode(self.sample.read_bytes()).decode("ascii")
        resp = self.client.post(
            "/api/detect/base64",
            json={"image": "data:image/jpeg;base64," + b64, "conf": 0.25, "return_image": False},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["success"])
        self.assertGreaterEqual(body["count"], 1)
        self.assertEqual(body["source"]["encoding"], "base64")

    def test_07_batch(self):
        data = {"images": [], "conf": "0.25", "return_image": "0"}
        for name in ("sample_01_lawn.jpg", "sample_02_curb.jpg"):
            p = SAMPLES_DIR / name
            if p.exists():
                data["images"].append((io.BytesIO(p.read_bytes()), name))
        if len(data["images"]) < 2:
            self.skipTest("样例图片不足 2 张")
        resp = self.client.post("/api/detect/batch", data=data, content_type="multipart/form-data")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["success"])
        self.assertEqual(body["total_images"], 2)
        self.assertEqual(body["succeeded"], 2)
        self.assertEqual(body["failed"], 0)
        self.assertGreaterEqual(body["total_detections"], 2)

    def test_08_no_detection_with_high_conf(self):
        """全黑图片应返回 0 个目标而不是报错。"""
        buf = io.BytesIO()
        Image.new("RGB", (256, 256), (0, 0, 0)).save(buf, format="PNG")
        buf.seek(0)
        resp = self.client.post(
            "/api/detect",
            data={"image": (buf, "black.png"), "conf": "0.25", "return_image": "0"},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["success"])
        self.assertEqual(body["count"], 0)
        self.assertFalse(body["detected"])
        self.assertEqual(body["max_confidence"], 0.0)

    def test_09_invalid_parameters(self):
        resp = self._post_image(conf=1.5)
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["error"]["code"], "INVALID_PARAMETER")
        resp = self._post_image(iou="abc")
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["error"]["code"], "INVALID_PARAMETER")

    def test_10_invalid_image_and_missing(self):
        resp = self.client.post(
            "/api/detect",
            data={"image": (io.BytesIO(b"not an image"), "fake.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["error"]["code"], "INVALID_IMAGE")
        resp = self.client.post(
            "/api/detect",
            data={"image": (io.BytesIO(b"hello"), "note.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["error"]["code"], "INVALID_IMAGE")
        resp = self.client.post("/api/detect", data={}, content_type="multipart/form-data")
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["error"]["code"], "MISSING_FILE")

    def test_11_404_and_405(self):
        resp = self.client.get("/api/not-exist")
        self.assertEqual(resp.status_code, 404)
        self.assertEqual(resp.get_json()["error"]["code"], "NOT_FOUND")
        resp = self.client.get("/api/detect")
        self.assertEqual(resp.status_code, 405)
        self.assertEqual(resp.get_json()["error"]["code"], "METHOD_NOT_ALLOWED")


if __name__ == "__main__":
    unittest.main(verbosity=2)
