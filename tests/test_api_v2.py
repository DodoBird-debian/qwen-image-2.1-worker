"""Tests for API v2 structured errors, telemetry, and backward-compatible schema improvements."""

import base64
from contextlib import contextmanager
import importlib
import io
import os
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from qwen_worker.config import Settings
from qwen_worker.images import encode_image
from qwen_worker.memory import GIB
from qwen_worker.requests import GenerationRequest, InputError, MAX_SEED
from qwen_worker.service import ImageService
from qwen_worker.transport import fit_output, json_bytes
from scripts.client import journal_received


def png_b64(size=(256, 128), color=(40, 80, 120)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class RequestSchemaV2Tests(unittest.TestCase):
    def test_string_seed_and_explicit_seeds_list(self):
        r1 = GenerationRequest.parse({"prompt": "hi", "seed": str(MAX_SEED), "num_images": 2})
        self.assertEqual(r1.seed, MAX_SEED)
        self.assertEqual(r1.resolved_seeds(), [MAX_SEED, 0])

        r2 = GenerationRequest.parse({"prompt": "hi", "seeds": [100, str(MAX_SEED), 5]})
        self.assertEqual(r2.num_images, 3)
        self.assertEqual(r2.seed, 100)
        self.assertEqual(r2.resolved_seeds(), [100, MAX_SEED, 5])

        with self.assertRaises(InputError):
            GenerationRequest.parse({"prompt": "hi", "seed": 1, "seeds": [1, 2]})
        with self.assertRaises(InputError):
            GenerationRequest.parse({"prompt": "hi", "seeds": [5, 5]})
        with self.assertRaises(InputError):
            GenerationRequest.parse({"prompt": "hi", "seeds": [1, 2], "num_images": 3})

    def test_reference_resolution_alias_and_intermediate_values(self):
        r = GenerationRequest.parse({"prompt": "hi", "reference_resolution": 768})
        self.assertEqual(r.output_resolution, 768)

        r2 = GenerationRequest.parse({"prompt": "hi", "output_resolution": 1280, "reference_resolution": 1280})
        self.assertEqual(r2.output_resolution, 1280)

        with self.assertRaises(InputError):
            GenerationRequest.parse({"prompt": "hi", "output_resolution": 512, "reference_resolution": 1024})
        with self.assertRaises(InputError):
            GenerationRequest.parse({"prompt": "hi", "reference_resolution": 600})

    def test_empty_negative_prompt_tolerated_at_cfg_1_but_nonempty_rejected(self):
        r = GenerationRequest.parse({"prompt": "hi", "true_cfg_scale": 1.0, "negative_prompt": ""})
        self.assertIsNone(r.negative_prompt)
        with self.assertRaises(InputError):
            GenerationRequest.parse({"prompt": "hi", "true_cfg_scale": 1.0, "negative_prompt": "blur"})

    def test_transparent_prompt_wrap_opt_out(self):
        wrapped = GenerationRequest.parse({"prompt": "a cube", "transparent": True})
        self.assertIn("RGBA image with transparency", wrapped.effective_prompt)
        unwrapped = GenerationRequest.parse({"prompt": "a cube", "transparent": True, "transparent_prompt_wrap": False})
        self.assertEqual(unwrapped.effective_prompt, "a cube")

    def test_sigmas_and_client_request_id_and_aspect_ratio_auto(self):
        r = GenerationRequest.parse({
            "prompt": "edit",
            "images": [png_b64((400, 200))],
            "aspect_ratio": "auto",
            "sigmas": [1.0, 0.7, 0.3],
            "client_request_id": "req-abc_123.45:6",
            "delivery_policy": "no_resize",
        })
        self.assertTrue(r.auto_aspect_ratio)
        self.assertEqual(r.sigmas, (1.0, 0.7, 0.3))
        self.assertEqual(r.client_request_id, "req-abc_123.45:6")
        self.assertEqual(r.delivery_policy, "no_resize")

        with self.assertRaises(InputError):
            GenerationRequest.parse({"prompt": "t2i", "aspect_ratio": "auto"})
        with self.assertRaises(InputError):
            GenerationRequest.parse({"prompt": "hi", "sigmas": [0.5, 0.8]})
        with self.assertRaises(InputError):
            GenerationRequest.parse({"prompt": "hi", "client_request_id": "bad id with spaces"})
        with self.assertRaises(InputError):
            GenerationRequest.parse({"prompt": "hi", "delivery_policy": "invalid"})


class TelemetryAndErrorTaxonomyTests(unittest.TestCase):
    def test_success_includes_timings_execution_request_summary_and_seed_str(self):
        calls = []

        def pipeline(**kwargs):
            calls.append(kwargs)
            count = kwargs.get("num_images_per_prompt", 1)
            return SimpleNamespace(images=[Image.new("RGB", (kwargs["width"], kwargs["height"])) for _ in range(count)])

        @contextmanager
        def job_context():
            yield {"allocated": 12_345_678, "reserved": 23_456_789}

        service = ImageService(pipeline, lambda s: s, Settings(), job_context=job_context, sampling_steps=8)
        result = service.handle({
            "id": "job-v2-1",
            "input": {
                "prompt": "Edit this",
                "images": [png_b64((512, 256))],
                "aspect_ratio": "auto",
                "reference_resolution": 512,
                "seeds": [99, MAX_SEED],
                "num_inference_steps": 25,
                "client_request_id": "client-req-1",
            },
        })
        self.assertEqual([img["seed"] for img in result["images"]], [99, MAX_SEED])
        self.assertEqual([img["seed_str"] for img in result["images"]], ["99", str(MAX_SEED)])
        # 512x256 ref at res 512 -> 2:1 aspect -> ~736x352 (rounded to 32)
        self.assertGreater(result["images"][0]["width"], result["images"][0]["height"])
        self.assertEqual(result["parameters"]["num_inference_steps"], 8)
        self.assertIn("transparent", result["parameters"])
        self.assertTrue(any("native 8-step schedule" in w for w in result["delivery"]["warnings"]))
        self.assertEqual(result["execution"]["route"], "parallel")
        self.assertEqual(result["execution"]["batch_plan"], [2])
        self.assertEqual(result["execution"]["peak_allocated_bytes"], 12_345_678)
        self.assertEqual(result["execution"]["peak_reserved_bytes"], 23_456_789)
        self.assertEqual(result["execution"]["cache_hit"], "none")
        self.assertEqual(result["request_summary"]["client_request_id"], "client-req-1")
        self.assertEqual(result["request_summary"]["steps_requested"], 25)
        self.assertEqual(result["request_summary"]["steps_executed"], 8)
        for key in ("lock_wait_s", "decode_refs_s", "preflight_s", "inference_s", "encoding_s", "fit_s", "total_s"):
            self.assertIn(key, result["timings"])

    def test_structured_error_codes_for_validation_vram_oom_and_internal(self):
        handler = importlib.import_module("handler")
        service = ImageService(Mock(), lambda s: s, Settings(), memory_budget=lambda: 1024)
        with patch.object(handler, "get_service", return_value=service), patch.object(handler.logger, "disabled", True):
            val = handler.handler({"input": {"prompt": ""}})
            self.assertEqual(val["error_code"], "VALIDATION_ERROR")
            self.assertFalse(val["retryable"])
            self.assertNotIn("refresh_worker", val)

            vram = handler.handler({"input": {"prompt": "test", "width": 512, "height": 512}})
            self.assertEqual(vram["error_code"], "VRAM_EXCEEDED")
            self.assertFalse(vram["retryable"])
            self.assertNotIn("refresh_worker", vram)
            self.assertIn("phase", vram["details"])

        boom_service = ImageService(Mock(side_effect=RuntimeError("boom")), lambda s: s, Settings())
        with patch.object(handler, "get_service", return_value=boom_service), patch.object(handler.logger, "disabled", True):
            err = handler.handler({"input": {"prompt": "test", "width": 256, "height": 256}})
            self.assertEqual(err["error_code"], "INTERNAL_ERROR")
            self.assertTrue(err["refresh_worker"])

    def test_delivery_policies_strict_no_resize_and_no_partial(self):
        noisy = Image.frombytes("RGBA", (512, 512), random.Random(7).randbytes(512 * 512 * 4))
        originals = [(noisy, 42)]
        encoded = [encode_image(noisy, "png", 95, 42)]
        tight_budget = 60_000

        strict_req = GenerationRequest.parse({"prompt": "t", "width": 512, "height": 512, "delivery_policy": "strict"})
        with self.assertRaises(InputError) as ctx:
            fit_output({"images": list(encoded)}, originals, strict_req, tight_budget)
        self.assertEqual(ctx.exception.code, "SIZE_LIMIT_EXCEEDED")

        no_resize_req = GenerationRequest.parse({"prompt": "t", "width": 512, "height": 512, "delivery_policy": "no_resize"})
        out = {"images": list(encoded)}
        fit_output(out, originals, no_resize_req, tight_budget)
        self.assertEqual((out["images"][0]["width"], out["images"][0]["height"]), (512, 512))
        self.assertEqual(out["images"][0]["mime_type"], "image/jpeg")
        self.assertLessEqual(json_bytes(out), tight_budget)

    def test_config_max_output_bytes_env_and_cli_journal_preserves_telemetry(self):
        with patch.dict(os.environ, {"MAX_OUTPUT_BYTES": "9500000"}):
            self.assertEqual(Settings.from_env().max_output_bytes, 9_500_000)
        with patch.dict(os.environ, {"MAX_OUTPUT_BYTES": "20000000"}):
            with self.assertRaises(ValueError):
                Settings.from_env()

        with tempfile.TemporaryDirectory() as tmp:
            img = encode_image(Image.new("RGB", (64, 64)), "png", 95, 42)
            payload = {
                "id": "job-1",
                "status": "COMPLETED",
                "output": {
                    "model": "m",
                    "revision": "r",
                    "inference_seconds": 1.2,
                    "images": [img],
                    "delivery": {
                        "requested_images": 1, "returned_images": 1, "partial": False,
                        "warnings": [], "seeds": [{"seed": "42", "generated": True, "returned": True, "recovery_saved": True, "reason": "returned"}],
                        "recovery_errors": [{"seed": "43", "reason": "missing"}],
                    },
                    "timings": {"total_s": 1.5, "inference_s": 1.2},
                    "execution": {"route": "parallel", "batch_plan": [1], "offload": "model", "cache_hit": "none"},
                    "request_summary": {"width": 64, "height": 64, "client_request_id": "cid-1"},
                },
            }
            captured, _ = journal_received(payload, Path(tmp), endpoint_id="ep", job_id="job-1")
            out = captured["output"]
            self.assertEqual(out["delivery"]["recovery_errors"], [{"seed": "43", "reason": "missing"}])
            self.assertEqual(out["timings"]["total_s"], 1.5)
            self.assertEqual(out["execution"]["route"], "parallel")
            self.assertEqual(out["request_summary"]["client_request_id"], "cid-1")
            self.assertEqual(out["images"][0]["seed_str"], "42")


if __name__ == "__main__":
    unittest.main()
