"""Replay committed originals independently of GPU inference admission."""
import base64
import io
import json
import os
import random
import tempfile
import threading
import unittest
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from qwen_worker.config import Settings
from qwen_worker.images import encode_image
from qwen_worker.recovery import atomic_write, open_job, save_image
from qwen_worker.requests import InputError, MAX_SEED
from qwen_worker.service import GenerationStopped, ImageService, OUTPUT_ENVELOPE_HEADROOM


@contextmanager
def committed(job, count, *, seed=42, noisy=False):
    with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}):
        record = open_job(job)
        record[1].update(resolved_seed=seed, model={'id': Settings().model_id, 'revision': Settings().model_revision})
        atomic_write(record[0] / 'manifest.json', json.dumps(record[1]).encode())
        for index in range(count):
            image = Image.frombytes('RGBA', (256, 256), random.Random(index).randbytes(256 * 256 * 4)) if noisy \
                else Image.new('RGB', (256, 256), (42 + index, 0, 0))
            save_image(record, image, (seed + index) % (MAX_SEED + 1))
        yield record


def job(count=1, seed=42):
    return {'id': 'original-replay', 'input': {'prompt': 'fixture', 'width': 256, 'height': 256,
        'seed': seed, 'num_images': count,
        'images': [encode_image(Image.new('RGB', (256, 256)), 'png', 95, 0)['image_base64']]}}


class OriginalReplayTests(unittest.TestCase):
    def test_fresh_and_saved_pixels_share_initial_encoder_failure_fallback(self):
        for fmt in ('png', 'jpeg', 'webp'):
            record = job(); record['input']['output_format'] = fmt
            image = Image.new('RGB', (256, 256), (42, 0, 0))
            with self.subTest(format=fmt), committed(record, 1), \
                 patch('qwen_worker.service.encode_image', side_effect=OSError('Fixture initial encoder failure')), \
                 self.assertLogs('qwen_worker.service', level='ERROR'):
                gpu = Mock(side_effect=AssertionError('Replay reran inference'))
                recovered = ImageService(gpu, int, Settings(), memory_budget=lambda: 0).handle(record)
                pipeline = Mock(return_value=SimpleNamespace(images=[image]))
                fresh = ImageService(pipeline, int, Settings()).handle({'input': record['input']})
                gpu.assert_not_called(); pipeline.assert_called_once()
                self.assertEqual(recovered['images'], fresh['images'])
                self.assertEqual(recovered['delivery']['seeds'][0]['reason'], 'returned')
                self.assertTrue(recovered['delivery']['seeds'][0]['recovery_saved'])

    def test_one_initial_encoder_failure_preserves_all_saved_wrapped_seeds(self):
        record = job(4, MAX_SEED)

        def initial(image, fmt, quality, seed):
            if seed == 0:
                raise OSError('Fixture one initial encoding failed')
            return encode_image(image, fmt, quality, seed)

        with committed(record, 4, seed=MAX_SEED), \
             patch('qwen_worker.service.encode_image', side_effect=initial), \
             self.assertLogs('qwen_worker.service', level='ERROR'):
            result = ImageService(Mock(side_effect=AssertionError('Replay reran inference')), int,
                                  Settings(), memory_budget=lambda: 0).handle(record)
        self.assertEqual([image['seed'] for image in result['images']], [MAX_SEED, 0, 1, 2])
        self.assertTrue(all(row['returned'] and row['reason'] == 'returned' for row in result['delivery']['seeds']))
        self.assertLessEqual(len(json.dumps(result).encode()) + OUTPUT_ENVELOPE_HEADROOM, 8_000_000)

    def test_unencodable_saved_seed_does_not_block_healthy_encoded_sibling(self):
        record = job(2)

        def encode(image, fmt, quality, seed, **options):
            if seed == 42:
                raise OSError('Fixture all encodings failed for seed 42')
            return encode_image(image, fmt, quality, seed, **options)

        with committed(record, 2), patch('qwen_worker.service.encode_image', side_effect=encode), \
             patch('qwen_worker.transport.encode_image', side_effect=encode), \
             self.assertLogs(level='ERROR'):
            result = ImageService(Mock(side_effect=AssertionError('Replay reran inference')), int,
                                  Settings(), memory_budget=lambda: 0).handle(record)
        self.assertEqual([image['seed'] for image in result['images']], [43])
        self.assertEqual(result['delivery']['seeds'][0]['reason'], 'encoding_failed')
        self.assertTrue(result['delivery']['seeds'][0]['recovery_saved'])
        self.assertFalse(result.get('refresh_worker'))

    def test_failed_fallback_keeps_originals_for_later_retry_without_inference(self):
        record = job()
        with committed(record, 1) as (directory, _):
            original = (directory / '42.png').read_bytes()
            gpu = Mock(side_effect=AssertionError('Replay reran inference'))
            service = ImageService(gpu, int, Settings(), memory_budget=lambda: 0)
            with patch('qwen_worker.service.encode_image', side_effect=OSError('Fixture initial failure')), \
                 patch('qwen_worker.transport.encode_image', side_effect=OSError('Fixture fallback failure')), \
                 self.assertLogs(level='ERROR'), self.assertRaises(InputError):
                service.handle(record)
            self.assertEqual((directory / '42.png').read_bytes(), original)
            self.assertEqual(service.handle(record)['images'][0]['seed'], 42)
            gpu.assert_not_called()

    def test_partial_original_encoder_failure_keeps_seed_flags_after_missing_seed_generation(self):
        record = job(2)

        def encode(image, fmt, quality, seed, **options):
            if seed == 42:
                raise OSError('Fixture saved seed cannot encode')
            return encode_image(image, fmt, quality, seed, **options)

        pipeline = Mock(return_value=SimpleNamespace(images=[Image.new('RGB', (256, 256))]))
        with committed(record, 1), patch('qwen_worker.service.encode_image', side_effect=encode), \
             patch('qwen_worker.transport.encode_image', side_effect=encode), self.assertLogs(level='ERROR'):
            result = ImageService(pipeline, int, Settings()).handle(record)
        self.assertEqual(pipeline.call_args.kwargs['generator'], 43)
        pipeline.assert_called_once()
        self.assertEqual([image['seed'] for image in result['images']], [43])
        self.assertEqual(result['delivery']['seeds'][0]['reason'], 'encoding_failed')
        self.assertTrue(result['delivery']['seeds'][0]['recovery_saved'])

    def test_all_originals_bypass_every_gpu_hook_reference_decode_and_inference_lock(self):
        for count, start in ((1, 42), (4, MAX_SEED)):
            with self.subTest(count=count), committed(record := job(count, -1), count, seed=start):
                gpu = Mock(side_effect=AssertionError('Recovery used an inference hook'))
                service = ImageService(gpu, gpu, Settings(), memory_budget=lambda: 0,
                                       phase_budgets=gpu, preflight=gpu, job_context=gpu, release_memory=gpu)
                with ThreadPoolExecutor(max_workers=1) as executor:
                    service._lock.acquire()
                    try:
                        with patch('qwen_worker.service.decode_images', side_effect=AssertionError('Decoded inference references')):
                            result = executor.submit(service.handle, record).result(timeout=2)
                    finally:
                        service._lock.release()
                gpu.assert_not_called()
                self.assertEqual([image['seed'] for image in result['images']],
                                 [(start + i) % (MAX_SEED + 1) for i in range(count)])
                self.assertTrue(all(row['returned'] and row['recovery_saved'] for row in result['delivery']['seeds']))
                self.assertEqual(result['inference_seconds'], 0)
                self.assertFalse(result.get('refresh_worker'))

    def test_partial_original_set_still_requires_gpu_admission(self):
        record = job(2)
        pipeline = Mock(side_effect=AssertionError('Rejected job ran inference'))
        preflight = Mock()
        with committed(record, 1):
            with self.assertRaisesRegex(InputError, 'available'):
                ImageService(pipeline, int, Settings(), memory_budget=lambda: 0,
                             preflight=preflight).handle(record)
        pipeline.assert_not_called(); preflight.assert_called_once()

    def test_partial_replay_admits_only_missing_seeds_and_never_regenerates_saved_one(self):
        record = job(4)
        calls = []

        def pipeline(*, generator, **kwargs):
            calls.append(generator)
            return SimpleNamespace(images=[Image.new('RGB', (256, 256), (99, 0, 0))])

        with committed(record, 3):
            service = ImageService(pipeline, int, Settings())
            admission = Mock(return_value=(None, False)); service.check_memory = admission
            result = service.handle(record)
        self.assertEqual(calls, [45])
        self.assertEqual(admission.call_args.args[0].num_images, 1)
        self.assertEqual([image['seed'] for image in result['images']], [42, 43, 44, 45])

    def test_recovery_enforces_current_response_cap_without_inference(self):
        record = job()
        pipeline = Mock(side_effect=AssertionError('Replay ran inference'))
        with committed(record, 1, noisy=True):
            result = ImageService(pipeline, int, Settings(max_output_bytes=50_000), memory_budget=lambda: 0).handle(record)
        self.assertLessEqual(len(json.dumps(result).encode()) + OUTPUT_ENVELOPE_HEADROOM, 50_000)
        self.assertEqual(result['images'][0]['seed'], 42)
        with Image.open(io.BytesIO(base64.b64decode(result['images'][0]['image_base64']))) as image:
            image.load()
        pipeline.assert_not_called()

    def test_request_model_and_original_checksums_are_validated_before_replay(self):
        for conflict in ('request', 'model', 'checksum'):
            record = job()
            with self.subTest(conflict=conflict), committed(record, 1) as (directory, manifest):
                if conflict == 'request':
                    record['input']['prompt'] = 'different request'
                elif conflict == 'model':
                    manifest['model']['revision'] = 'different-model-revision'
                    atomic_write(directory / 'manifest.json', json.dumps(manifest).encode())
                else:
                    (directory / '42.png').write_bytes(b'damaged-original')
                pipeline = Mock(side_effect=AssertionError('Invalid recovery ran inference'))
                with self.assertRaises((ValueError, RuntimeError)):
                    ImageService(pipeline, int, Settings(), memory_budget=lambda: 0).handle(record)
                pipeline.assert_not_called()

    def test_cancellation_during_cpu_fit_preserves_original_for_next_attempt(self):
        record = job(); stop = threading.Event()
        with committed(record, 1) as (directory, _):
            original = (directory / '42.png').read_bytes()
            service = ImageService(Mock(side_effect=AssertionError('Replay ran inference')), int, Settings(),
                                   memory_budget=lambda: 0)
            native_fit = service._fit_output

            def cancel(*args, **kwargs):
                stop.set()
                return native_fit(*args, **kwargs)

            with patch.object(service, '_fit_output', side_effect=cancel), self.assertRaises(GenerationStopped):
                service.handle(record, stop_event=stop)
            self.assertEqual((directory / '42.png').read_bytes(), original)
            stop.clear()
            result = service.handle(record, stop_event=stop)
            self.assertEqual([image['seed'] for image in result['images']], [42])
