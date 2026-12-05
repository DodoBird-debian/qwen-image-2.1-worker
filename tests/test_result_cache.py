"""Derived-cache faults recover saved pixels without repeating paid inference."""
import base64
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

import handler
from qwen_worker.config import Settings
from qwen_worker.recovery import open_job
from qwen_worker.service import GenerationStopped, ImageService, OUTPUT_ENVELOPE_HEADROOM


class ResultCacheTests(unittest.TestCase):
    def test_request_and_manifest_model_mismatch_are_not_treated_as_cache_damage(self):
        for mismatch in ('request', 'model'):
            with self.subTest(mismatch=mismatch), tempfile.TemporaryDirectory() as root, \
                 patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}):
                job, _, directory, _ = self.fixture()
                before = (directory / 'result.json').read_bytes()
                if mismatch == 'request': job['input']['prompt'] = 'different request'
                else:
                    manifest = json.loads((directory / 'manifest.json').read_bytes())
                    manifest['model']['revision'] = 'different model'
                    (directory / 'manifest.json').write_text(json.dumps(manifest))
                with self.assertRaises((ValueError, RuntimeError)):
                    ImageService(Mock(side_effect=AssertionError('Invalid identity ran inference')), int, Settings()).handle(job)
                self.assertEqual((directory / 'result.json').read_bytes(), before)
                self.assertEqual(list(directory.glob('result.invalid-*.json')), [])

    def test_cancellation_after_cache_decode_preserves_valid_cache(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}):
            job, _, directory, _ = self.fixture()
            before = (directory / 'result.json').read_bytes(); stop = threading.Event()
            native_load = Image.Image.load

            def load(image, *args, **kwargs):
                result = native_load(image, *args, **kwargs); stop.set(); return result

            with patch.object(Image.Image, 'load', load), self.assertRaises(GenerationStopped):
                ImageService(Mock(side_effect=AssertionError('Cache repeated inference')), int,
                             Settings()).handle(job, stop_event=stop)
            self.assertEqual((directory / 'result.json').read_bytes(), before)
            self.assertEqual(list(directory.glob('result.invalid-*.json')), [])

    def fixture(self, count=1, noisy=False):
        calls = []

        def pipeline(*, generator, **kwargs):
            calls.append(generator)
            seeds = generator if isinstance(generator, list) else [generator]
            images = [Image.frombytes('RGBA', (256, 256), random.Random(seed).randbytes(256 * 256 * 4))
                      if noisy else Image.new('RGB', (256, 256), (seed, 0, 0)) for seed in seeds]
            return SimpleNamespace(images=images)

        job = {'id': 'cache-fixture', 'input': {'prompt': 'fixture', 'width': 256, 'height': 256,
                                               'seed': 42, 'num_images': count}}
        result = ImageService(pipeline, int, Settings()).handle(job)
        return job, result, open_job(job)[0], calls

    def replay(self, job):
        gpu = Mock(side_effect=AssertionError('Cache fault repeated inference'))
        service = ImageService(gpu, gpu, Settings(), memory_budget=lambda: 0, preflight=gpu)
        with patch.object(handler, 'get_service', return_value=service):
            result = handler.handler(job)
        gpu.assert_not_called()
        self.assertIsInstance(result, dict)
        self.assertNotIn('error', result)
        self.assertFalse(result.get('refresh_worker'))
        return result

    def test_malformed_and_semantically_invalid_caches_rebuild_and_keep_suspect_bytes(self):
        for fault in ('json', 'empty', 'shape', 'base64', 'pixels', 'truncated', 'seed', 'duplicate', 'dimensions',
                      'mime', 'model', 'delivery', 'checksum'):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as root, \
                 patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}):
                job, original, directory, calls = self.fixture(2 if fault == 'duplicate' else 1)
                value = json.loads(json.dumps(original))
                frame = value['images'][0]
                if fault == 'empty': value['images'] = []
                elif fault == 'shape': value = []
                elif fault == 'base64': frame['image_base64'] = '!'
                elif fault == 'pixels': frame['image_base64'] = base64.b64encode(b'not an image').decode()
                elif fault == 'truncated': frame['image_base64'] = base64.b64encode(base64.b64decode(frame['image_base64'])[:-8]).decode()
                elif fault == 'seed': frame['seed'] = 43
                elif fault == 'duplicate': value['images'][1] = dict(frame)
                elif fault == 'dimensions': frame['width'] = 1
                elif fault == 'mime': frame['mime_type'] = 'image/jpeg'
                elif fault == 'model': value['revision'] = 'different-model'
                elif fault == 'delivery': value['delivery']['seeds'][0]['returned'] = False
                elif fault == 'checksum': value['parameters']['use_kv_cache'] = False
                suspect = b'{' if fault == 'json' else json.dumps(value).encode()
                (directory / 'result.json').write_bytes(suspect)
                if fault != 'checksum':
                    # Exercise schema/native validation beyond the content hash.
                    metadata = json.loads((directory / 'result.meta.json').read_bytes())
                    metadata['sha256'] = hashlib.sha256(suspect).hexdigest()
                    (directory / 'result.meta.json').write_text(json.dumps(metadata))
                with patch('qwen_worker.result_cache.logger.warning') as diagnostic:
                    result = self.replay(job)
                self.assertEqual(result['images'], original['images'])
                for key in ('model', 'revision', 'parameters', 'delivery'):
                    self.assertEqual(result[key], original[key])
                self.assertEqual(len(calls), 1)
                quarantined = list(directory.glob('result.invalid-*.json'))
                self.assertTrue(any(path.read_bytes() == suspect for path in quarantined))
                diagnostic.assert_called()
                self.assertEqual(self.replay(job)['images'], original['images'])

    def test_legacy_valid_cache_is_checked_and_returned_without_reading_originals(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}):
            job, original, directory, _ = self.fixture()
            (directory / 'result.meta.json').unlink()
            # Valid inline bytes remain useful even when originals are unavailable.
            (directory / '42.png').unlink()
            self.assertEqual(self.replay(job)['images'], original['images'])
            self.assertEqual(list(directory.glob('result.invalid-*.json')), [])

    def test_read_error_is_quarantined_and_quarantine_failure_preserves_file_without_writes(self):
        for quarantine_fails in (False, True):
            with self.subTest(quarantine_fails=quarantine_fails), tempfile.TemporaryDirectory() as root, \
                 patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}):
                job, original, directory, _ = self.fixture()
                suspect = (directory / 'result.json').read_bytes()
                native_read, native_rename = Path.read_bytes, Path.rename

                def read(path):
                    if path == directory / 'result.json': raise PermissionError('Fixture cache read denied')
                    return native_read(path)

                def rename(path, destination):
                    if quarantine_fails and path == directory / 'result.json':
                        raise PermissionError('Fixture quarantine denied')
                    return native_rename(path, destination)

                with patch.object(Path, 'read_bytes', read), patch.object(Path, 'rename', rename), \
                     self.assertLogs('qwen_worker.result_cache', level='WARNING'):
                    self.assertEqual(self.replay(job)['images'], original['images'])
                if quarantine_fails:
                    self.assertEqual((directory / 'result.json').read_bytes(), suspect)
                else:
                    self.assertTrue(any(path.read_bytes() == suspect for path in directory.glob('result.invalid-*.json')))

    def test_current_cap_rebuilds_a_previously_valid_large_cache_on_cpu(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}):
            job, original, _, _ = self.fixture(noisy=True)
            self.assertGreater(len(json.dumps(original).encode()), 50_000)
            gpu = Mock(side_effect=AssertionError('Resizing cache ran inference'))
            with self.assertLogs('qwen_worker.result_cache', level='WARNING'):
                result = ImageService(gpu, gpu, Settings(max_output_bytes=50_000), memory_budget=lambda: 0).handle(job)
            self.assertLessEqual(len(json.dumps(result).encode()) + OUTPUT_ENVELOPE_HEADROOM, 50_000)
            gpu.assert_not_called()

    def test_missing_or_damaged_originals_never_turn_bad_cache_into_fresh_inference(self):
        for fault in ('missing', 'checksum', 'no-manifest-images'):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as root, \
                 patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}):
                job, _, directory, _ = self.fixture()
                (directory / 'result.json').write_text('{')
                if fault == 'missing': (directory / '42.png').unlink()
                elif fault == 'checksum': (directory / '42.png').write_bytes(b'damaged')
                else:
                    manifest = json.loads((directory / 'manifest.json').read_bytes()); manifest['images'] = []
                    (directory / 'manifest.json').write_text(json.dumps(manifest))
                    (directory / '42.image.json').unlink()
                gpu = Mock(side_effect=AssertionError('Damaged cache regenerated output'))
                for attempt in range(2):
                    with patch.object(handler, 'get_service', return_value=ImageService(gpu, gpu, Settings())), \
                         self.assertLogs(level='WARNING'):
                        result = handler.handler(job)
                    self.assertIn('error', result)
                gpu.assert_not_called()

    def test_damaged_cache_with_partial_originals_returns_only_saved_seeds_without_filling_gaps(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}):
            job, _, directory, _ = self.fixture(2)
            manifest = json.loads((directory / 'manifest.json').read_bytes())
            manifest['images'] = manifest['images'][:1]
            (directory / 'manifest.json').write_text(json.dumps(manifest))
            (directory / '43.image.json').unlink(); (directory / '43.png').unlink()
            (directory / 'result.json').write_text('{')
            with self.assertLogs('qwen_worker.result_cache', level='WARNING'):
                result = self.replay(job)
            self.assertEqual([image['seed'] for image in result['images']], [42])
            self.assertTrue(result['delivery']['partial'])
            self.assertEqual(self.replay(job)['images'], result['images'])

    def test_rebuilt_cache_survives_fresh_process_without_pipeline_or_model_loading(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}):
            job, original, directory, _ = self.fixture()
            (directory / 'result.json').write_text('{')
            program = '''
import json, sys
from qwen_worker.config import Settings
from qwen_worker.service import ImageService
def forbidden(*args, **kwargs): raise AssertionError('Replay repeated inference')
output=ImageService(forbidden,forbidden,Settings(),memory_budget=lambda:0).handle(json.loads(sys.argv[1]))
print(json.dumps(output))
'''
            for attempt in range(2):
                process = subprocess.run([sys.executable, '-c', program, json.dumps(job)],
                                         capture_output=True, text=True, check=True)
                self.assertEqual(json.loads(process.stdout)['images'], original['images'])
