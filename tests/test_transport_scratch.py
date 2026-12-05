"""Scratch failures must not discard already deliverable in-memory encodings."""
import copy
import errno
import json
import random
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from qwen_worker.config import Settings
from qwen_worker.images import encode_image
from qwen_worker.requests import GenerationRequest
from qwen_worker.service import GenerationStopped, ImageService
from qwen_worker.transport import fit_output, json_bytes


class ScratchIndependenceTests(unittest.TestCase):
    def test_small_service_result_survives_unavailable_scratch_without_reencoding(self):
        for code in (errno.ENOSPC, errno.EACCES):
            with self.subTest(errno=code):
                image = Image.new('RGBA', (256, 256), (20, 40, 60, 128))
                calls = []

                def pipeline(**kwargs):
                    calls.append(kwargs)
                    return SimpleNamespace(images=[image])

                with patch('qwen_worker.transport.tempfile.TemporaryDirectory',
                           side_effect=OSError(code, 'Fixture scratch unavailable')) as scratch, \
                     patch('qwen_worker.transport.encode_image', side_effect=AssertionError('Unexpected reencoding')):
                    result = ImageService(pipeline, int, Settings()).handle({'input': {
                        'prompt': 'fixture', 'width': 256, 'height': 256, 'seed': 42}})
                self.assertEqual(len(calls), 1)
                scratch.assert_not_called()
                self.assertEqual(result['images'][0]['seed'], 42)
                self.assertEqual(result['delivery']['seeds'][0]['reason'], 'returned')

    def test_complete_metadata_and_exact_boundary_precede_scratch_admission(self):
        image = Image.new('RGBA', (256, 256), (20, 40, 60, 128))
        request = GenerationRequest.parse({'prompt': 'fixture', 'num_images': 2, 'seed': 42})
        original = {'images': [encode_image(image, 'png', 95, 42)],
                    'delivery': {'warnings': ['Originals saved.'], 'seeds': [
                        {'seed': '42', 'generated': True, 'recovery_saved': True}]}}
        control = copy.deepcopy(original)
        fit_output(control, [(image, 42)], request, 8_000_000, generation_failed=True)
        size = len(json.dumps(control, ensure_ascii=True).encode())
        self.assertEqual(size, json_bytes(control))
        self.assertGreater(size, json_bytes(original))
        for budget in (size, size - 1):
            with self.subTest(budget=budget):
                result = copy.deepcopy(original)
                with patch('qwen_worker.transport.tempfile.TemporaryDirectory',
                           side_effect=OSError(errno.ENOSPC, 'Fixture')) as scratch:
                    if budget == size:
                        self.assertEqual(fit_output(result, [(image, 42)], request, budget,
                                                    generation_failed=True), size)
                        self.assertEqual(result, control)
                        scratch.assert_not_called()
                    else:
                        with self.assertRaises(OSError):
                            fit_output(result, [(image, 42)], request, budget, generation_failed=True)
                        scratch.assert_called_once()
                        self.assertEqual(result, original)
        self.assertIn('Originals saved.', control['delivery']['warnings'])
        self.assertTrue(control['delivery']['seeds'][0]['recovery_saved'])
        self.assertEqual(control['delivery']['seeds'][1]['reason'], 'not_generated')

    def test_oversized_output_still_fits_after_an_optional_candidate_write_fails(self):
        image = Image.frombytes('RGBA', (256, 256), random.Random(42).randbytes(256 * 256 * 4))
        request = GenerationRequest.parse({'prompt': 'fixture', 'output_format': 'jpeg'})
        result = {'images': [encode_image(image, 'jpeg', 95, 42)]}
        original_write = Path.write_bytes
        writes = []

        def fail_first(path, data):
            writes.append(path)
            if len(writes) == 1:
                raise OSError(errno.ENOSPC, 'Fixture optional candidate failure')
            return original_write(path, data)

        self.assertGreater(json_bytes(result), 60_000)
        with patch.object(Path, 'write_bytes', fail_first), \
             patch('qwen_worker.transport.encode_image', wraps=encode_image) as encoder, \
             self.assertLogs('qwen_worker.transport', level='ERROR'):
            fit_output(result, [(image, 42)], request, 60_000)
        self.assertGreaterEqual(len(writes), 2)
        self.assertTrue(encoder.called)
        self.assertLessEqual(len(json.dumps(result).encode()), 60_000)
        self.assertEqual(result['images'][0]['seed'], 42)

    def test_fitting_shortcut_honors_cancellation(self):
        image = Image.new('RGB', (256, 256))
        result = {'images': [encode_image(image, 'png', 95, 42)]}
        stop = threading.Event(); stop.set()
        with self.assertRaises(GenerationStopped), \
             patch('qwen_worker.transport.tempfile.TemporaryDirectory', side_effect=AssertionError('Unexpected scratch')):
            fit_output(result, [(image, 42)], GenerationRequest.parse({'prompt': 'fixture'}),
                       8_000_000, stop_event=stop)
