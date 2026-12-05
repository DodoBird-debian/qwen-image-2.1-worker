"""Comprehensive v1 API compatibility regression suite for qwen-image-2.1-worker.

Verifies that pure v1 requests, response fields, error semantics, legacy recovery/cache
records, and CLI collection remain 100% compatible after API v2 extensions.
"""

import base64
import hashlib
import importlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from qwen_worker.config import Settings
from qwen_worker.images import encode_image
from qwen_worker.requests import ASPECT_RATIOS, GenerationRequest, InputError, MAX_SEED
from qwen_worker.service import ImageService
from scripts.client import journal_received, save_images


def make_png_b64(size=(64, 64), mode="RGB", color=(30, 60, 90)):
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_service(image_mode="RGB", image_size=(256, 256), color=(10, 20, 30), **kwargs):
    calls = []

    def pipeline(**call_kwargs):
        calls.append(call_kwargs)
        count = call_kwargs.get("num_images_per_prompt", 1)
        w, h = call_kwargs["width"], call_kwargs["height"]
        return SimpleNamespace(images=[Image.new(image_mode, (w, h), color) for _ in range(count)])

    return ImageService(pipeline, lambda seed: seed, Settings(), **kwargs), calls


class V1RequestContractTests(unittest.TestCase):
    def test_minimal_v1_request_preserves_exact_defaults(self):
        req = GenerationRequest.parse({"prompt": "A red cube"})
        self.assertEqual(req.prompt, "A red cube")
        self.assertEqual((req.width, req.height), (1024, 1024))
        self.assertEqual(req.steps, 40)
        self.assertEqual(req.num_images, 1)
        self.assertEqual(req.images, ())
        self.assertFalse(req.transparent)
        self.assertEqual(req.output_format, "png")
        self.assertEqual(req.quality, 95)
        self.assertEqual(req.true_cfg_scale, 1.0)
        self.assertIsNone(req.negative_prompt)
        self.assertEqual(req.output_resolution, 1024)
        self.assertTrue(req.use_kv_cache)
        self.assertTrue(0 <= req.seed <= MAX_SEED)
        self.assertEqual(req.delivery_policy, "fit")

    def test_all_seven_v1_aspect_ratios_and_exclusivity(self):
        for ratio, expected in ASPECT_RATIOS.items():
            with self.subTest(ratio=ratio):
                req = GenerationRequest.parse({"prompt": "cube", "aspect_ratio": ratio})
                self.assertEqual((req.width, req.height), expected)
        with self.assertRaises(InputError):
            GenerationRequest.parse({"prompt": "cube", "aspect_ratio": "1:1", "width": 512, "height": 512})
        with self.assertRaises(InputError):
            GenerationRequest.parse({"prompt": "cube", "aspect_ratio": "21:9"})

    def test_v1_dimension_and_type_validation(self):
        for bad in (
            {"width": 512},
            {"height": 512},
            {"width": 250, "height": 256},
            {"width": 256, "height": 260},
            {"width": 4096, "height": 4096},
            {"width": True, "height": 256},
            {"num_inference_steps": 0},
            {"num_inference_steps": 101},
            {"num_images": 0},
            {"num_images": 5},
            {"quality": 0},
            {"quality": 101},
            {"transparent": "true"},
            {"use_kv_cache": 1},
            {"output_format": "gif"},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(InputError):
                    GenerationRequest.parse({"prompt": "cube", **bad})

    def test_v1_prompt_cfg_and_negative_prompt_rules(self):
        req = GenerationRequest.parse({"prompt": "\u0085\u001c A vase \u001f"})
        self.assertEqual(req.prompt, "A vase")
        self.assertEqual(GenerationRequest.parse({"prompt": "\ufeff"}).prompt, "\ufeff")

        cfg_req = GenerationRequest.parse({"prompt": "cube", "true_cfg_scale": 2})
        self.assertEqual(cfg_req.true_cfg_scale, 2.0)
        self.assertEqual(cfg_req.negative_prompt, "")

        with self.assertRaises(InputError):
            GenerationRequest.parse({"prompt": "cube", "negative_prompt": "text", "true_cfg_scale": 1.0})
        for bad_cfg in (0.5, 20.5, float("nan"), float("inf"), True):
            with self.assertRaises(InputError):
                GenerationRequest.parse({"prompt": "cube", "true_cfg_scale": bad_cfg})

    def test_v1_transparent_prompt_wrap_and_jpeg_rejection(self):
        req = GenerationRequest.parse({"prompt": "A glass sphere", "transparent": True, "output_format": "webp"})
        self.assertEqual(
            req.effective_prompt,
            "This is an RGBA image with transparency. A glass sphere "
            "The image has alpha channel and the background is transparent.",
        )
        with self.assertRaises(InputError):
            GenerationRequest.parse({"prompt": "A glass sphere", "transparent": True, "output_format": "jpeg"})

    def test_v1_references_data_uri_and_output_resolution(self):
        raw = make_png_b64()
        uri = f"data:image/png;base64,{raw}"
        for res in (512, 1024, 2048):
            req = GenerationRequest.parse({"prompt": "edit", "images": [raw, uri], "output_resolution": res})
            self.assertEqual(len(req.images), 2)
            self.assertEqual(req.output_resolution, res)
        with self.assertRaises(InputError):
            GenerationRequest.parse({"prompt": "edit", "images": [raw] * 11})

    def test_v1_unknown_fields_still_rejected(self):
        for field in ("mask", "mask_image", "strength", "guidance_scale", "batch_size", "asynchronous"):
            with self.subTest(field=field):
                with self.assertRaises(InputError):
                    GenerationRequest.parse({"prompt": "cube", field: 1})


class V1ResponseAndErrorCompatTests(unittest.TestCase):
    def test_v1_wire_response_contract_and_63bit_seed_wrap(self):
        service, calls = make_service(image_mode="RGBA", color=(20, 40, 60, 128))
        result = service.handle({
            "id": "v1-job-wrap",
            "input": {
                "prompt": "Transparent cube",
                "width": 256,
                "height": 256,
                "num_inference_steps": 12,
                "seed": MAX_SEED,
                "num_images": 4,
                "transparent": True,
                "output_format": "webp",
                "quality": 90,
                "true_cfg_scale": 1,
                "output_resolution": 1024,
                "use_kv_cache": True,
            },
        })
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["generator"], [MAX_SEED, 0, 1, 2])
        self.assertEqual(result["model"], Settings().model_id)
        self.assertEqual(result["revision"], Settings().model_revision)
        self.assertEqual(result["parameters"]["num_inference_steps"], 12)
        self.assertEqual(result["parameters"]["true_cfg_scale"], 1.0)
        self.assertEqual(result["parameters"]["output_resolution"], 1024)
        self.assertTrue(result["parameters"]["use_kv_cache"])
        self.assertIsInstance(result["inference_seconds"], float)

        expected_seeds = [MAX_SEED, 0, 1, 2]
        self.assertEqual([img["seed"] for img in result["images"]], expected_seeds)
        for img in result["images"]:
            self.assertEqual(img["mime_type"], "image/webp")
            self.assertEqual((img["width"], img["height"]), (256, 256))
            with Image.open(io.BytesIO(base64.b64decode(img["image_base64"]))) as decoded:
                self.assertEqual(decoded.format, "WEBP")
                self.assertEqual(decoded.size, (256, 256))
                self.assertEqual(decoded.getpixel((0, 0))[3], 128)

        delivery = result["delivery"]
        self.assertEqual(delivery["requested_images"], 4)
        self.assertEqual(delivery["returned_images"], 4)
        self.assertFalse(delivery["partial"])
        self.assertEqual([row["seed"] for row in delivery["seeds"]], [str(s) for s in expected_seeds])
        self.assertTrue(all(row["generated"] and row["returned"] and row["reason"] == "returned" for row in delivery["seeds"]))

    def test_v1_handler_error_and_refresh_semantics_preserved(self):
        handler = importlib.import_module("handler")
        service, calls = make_service()
        with patch.object(handler, "get_service", return_value=service), patch.object(handler.logger, "disabled", True):
            bad = handler.handler({"input": {"prompt": "cube", "output_format": "bmp"}})
            self.assertIn("error", bad)
            self.assertIsInstance(bad["error"], str)
            self.assertNotIn("refresh_worker", bad)
            self.assertEqual(len(calls), 0)

            # Worker stays warm and handles next v1 job normally.
            good = handler.handler({"input": {"prompt": "cube", "width": 256, "height": 256, "seed": 7}})
            self.assertEqual(len(good["images"]), 1)
            self.assertEqual(good["images"][0]["seed"], 7)

        broken = ImageService(Mock(side_effect=RuntimeError("gpu fault")), lambda s: s, Settings())
        with patch.object(handler, "get_service", return_value=broken), patch.object(handler.logger, "disabled", True):
            crash = handler.handler({"input": {"prompt": "cube", "width": 256, "height": 256}})
            self.assertIn("error", crash)
            self.assertTrue(crash.get("refresh_worker"))

    def test_legacy_v1_result_cache_replays_without_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            job_input = {"prompt": "legacy cache", "width": 256, "height": 256, "seed": 42}
            job = {"id": "legacy-v1-cache-job", "input": job_input}
            key = hashlib.sha256(job["id"].encode()).hexdigest()
            req_sha = hashlib.sha256(json.dumps(job_input, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            job_dir = Path(tmp) / key
            job_dir.mkdir(parents=True)

            img_buf = io.BytesIO()
            Image.new("RGB", (256, 256), (11, 22, 33)).save(img_buf, format="PNG")
            img_bytes = img_buf.getvalue()
            (job_dir / "42.png").write_bytes(img_bytes)
            model = {"id": Settings().model_id, "revision": Settings().model_revision}
            manifest = {
                "job_id": job["id"],
                "request_sha256": req_sha,
                "model": model,
                "resolved_seed": 42,
                "images": [{
                    "seed": 42, "file": "42.png", "mime_type": "image/png",
                    "width": 256, "height": 256, "sha256": hashlib.sha256(img_bytes).hexdigest(),
                }],
            }
            (job_dir / "manifest.json").write_text(json.dumps(manifest))

            # Pure v1 cached result (no timings/execution/request_summary/seed_str/transparent).
            legacy_result = {
                "model": model["id"],
                "revision": model["revision"],
                "parameters": {"num_inference_steps": 40, "true_cfg_scale": 1.0, "output_resolution": 1024, "use_kv_cache": True},
                "images": [{
                    "image_base64": base64.b64encode(img_bytes).decode("ascii"),
                    "mime_type": "image/png", "width": 256, "height": 256, "seed": 42,
                }],
                "inference_seconds": 3.5,
                "delivery": {
                    "requested_images": 1, "returned_images": 1, "partial": False, "warnings": [],
                    "seeds": [{"seed": "42", "generated": True, "returned": True, "recovery_saved": True, "reason": "returned"}],
                },
            }
            result_bytes = json.dumps(legacy_result).encode()
            (job_dir / "result.json").write_bytes(result_bytes)
            (job_dir / "result.meta.json").write_text(json.dumps({
                "version": 1, "sha256": hashlib.sha256(result_bytes).hexdigest(),
                "request_sha256": req_sha, "model": model,
            }))

            service, calls = make_service()
            with patch.dict(os.environ, {"QWEN_RECOVERY_DIR": tmp}):
                replayed = service.handle(job)
            self.assertEqual(len(calls), 0)
            self.assertEqual(replayed["images"][0]["seed"], 42)
            self.assertEqual(replayed["delivery"]["returned_images"], 1)

    def test_cli_collects_pure_v1_response_without_v2_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            out_dir.mkdir()
            raw = make_png_b64((64, 64), "RGB", (5, 10, 15))
            pure_v1 = {
                "id": "v1-cli-1",
                "status": "COMPLETED",
                "output": {
                    "model": "Qwen/Qwen-Image-2.1",
                    "revision": "790c92633540aa0cb11d9abf19eb46d861714758",
                    "parameters": {"num_inference_steps": 40, "true_cfg_scale": 1.0, "output_resolution": 1024, "use_kv_cache": True},
                    "images": [{"image_base64": raw, "mime_type": "image/png", "width": 64, "height": 64, "seed": 42}],
                    "inference_seconds": 2.0,
                },
            }
            captured, _ = journal_received(pure_v1, out_dir, endpoint_id="ep-v1", job_id="v1-cli-1")
            summary = save_images(captured, out_dir)
            self.assertEqual(len(summary["images"]), 1)
            self.assertTrue(Path(summary["images"][0]["path"]).exists())


if __name__ == "__main__":
    unittest.main()
