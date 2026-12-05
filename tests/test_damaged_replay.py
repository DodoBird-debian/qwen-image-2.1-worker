"""One unavailable original must not discard healthy paid output or trigger GPU work."""
import base64
import hashlib
import io
import json
import os
from contextlib import contextmanager
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import handler
from qwen_worker.config import Settings
from qwen_worker.recovery import RecoveryError, atomic_write, open_job, save_image
from qwen_worker.saved_images import read_originals
from qwen_worker.service import GenerationStopped, ImageService


@contextmanager
def fixture(count=3, saved=3):
    with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}):
        job = {'id': 'damaged-replay', 'input': {'prompt': 'fixture', 'seed': 42,
               'width': 256, 'height': 256, 'num_images': count}}
        recovery = open_job(job)
        recovery[1].update(resolved_seed=42, model={'id': Settings().model_id, 'revision': Settings().model_revision})
        for seed in range(42, 42 + saved):
            with Image.new('RGB', (256, 256), (seed, 0, 0)) as image:
                save_image(recovery, image, seed)
        atomic_write(recovery[0] / 'manifest.json', json.dumps(recovery[1]).encode())
        yield job, recovery


def service():
    gpu = Mock(side_effect=AssertionError('Damaged original caused GPU work'))
    return ImageService(gpu, gpu, Settings(), memory_budget=gpu, phase_budgets=gpu,
                        preflight=gpu, release_memory=gpu, job_context=gpu), gpu


class DamagedReplayTests(unittest.TestCase):
    def test_each_missing_position_returns_only_healthy_pixels_with_truthful_outcomes(self):
        for bad in (42, 43, 44):
            with self.subTest(seed=bad), fixture() as (job, recovery):
                directory, manifest = recovery
                before = {seed: (directory / f'{seed}.png').read_bytes() for seed in (42, 43, 44)}
                (directory / f'{bad}.png').unlink()
                running, gpu = service()
                with patch.object(handler, 'get_service', return_value=running):
                    output = handler.handler(job)
                self.assertNotIn('error', output); self.assertFalse(output.get('refresh_worker'))
                healthy = {42, 43, 44} - {bad}
                self.assertEqual({row['seed'] for row in output['images']}, healthy)
                self.assertEqual(output['inference_seconds'], 0)
                self.assertTrue(output['delivery']['partial'])
                self.assertEqual(output['delivery']['recovery_errors'], [{'seed': str(bad), 'reason': 'missing'}])
                for row in output['delivery']['seeds']:
                    if int(row['seed']) == bad:
                        self.assertEqual(row, dict(seed=str(bad), generated=True, returned=False,
                                                  recovery_saved=False, reason='recovery_unavailable'))
                    else:
                        self.assertTrue(row['returned'] and row['recovery_saved'])
                for entry in output['images']:
                    self.assertEqual((directory / f"{entry['seed']}.png").read_bytes(), before[entry['seed']])
                    with Image.open(io.BytesIO(base64.b64decode(entry['image_base64']))) as image:
                        image.load(); self.assertEqual(image.getpixel((0, 0)), (entry['seed'], 0, 0))
                self.assertFalse((directory / 'result.json').exists())
                # No outbox has been committed yet: an explicit file repair can
                # restore full CPU replay, without a stale partial derived cache.
                (directory / f'{bad}.png').write_bytes(before[bad])
                repaired = running.handle(job)
                self.assertEqual({row['seed'] for row in repaired['images']}, {42, 43, 44})
                gpu.assert_not_called()

    def test_checksum_decode_metadata_dimensions_and_file_limits_isolate_the_bad_seed(self):
        for fault in ('checksum', 'decode', 'dimensions', 'metadata', 'symlink', 'size'):
            with self.subTest(fault=fault), fixture() as (job, recovery):
                directory, manifest = recovery; entry = manifest['images'][1]
                path = directory / '43.png'
                if fault in ('checksum', 'decode'): path.write_bytes(b'invalid PNG')
                if fault == 'dimensions':
                    with Image.new('RGB', (128, 256)) as image: image.save(path)
                if fault in ('decode', 'dimensions'): entry['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
                if fault == 'metadata': entry['file'] = '../outside.png'
                if fault == 'symlink': path.unlink(); path.symlink_to(directory / '42.png')
                if fault == 'size':
                    with path.open('wb') as stream: stream.truncate(256 * 256 * 5 + 65537)
                atomic_write(directory / 'manifest.json', json.dumps(manifest).encode())
                running, gpu = service(); result = running.handle(job)
                self.assertEqual([entry['seed'] for entry in result['images']], [42, 44])
                self.assertEqual(result['delivery']['recovery_errors'][0]['reason'],
                                 'decode' if fault == 'dimensions' else 'metadata' if fault == 'symlink' else fault)
                self.assertFalse(result.get('refresh_worker')); gpu.assert_not_called()

    def test_damage_prevents_generation_of_other_never_committed_gaps(self):
        with fixture(count=4) as (job, recovery):
            (recovery[0] / '43.png').unlink()
            running, gpu = service()
            with patch('qwen_worker.service.decode_images', side_effect=AssertionError('Decoded GPU references')):
                result = running.handle(job)
            self.assertEqual([entry['seed'] for entry in result['images']], [42, 44])
            self.assertEqual(result['delivery']['seeds'][3], dict(seed='45', generated=False, returned=False,
                                                                recovery_saved=False, reason='not_generated'))
            gpu.assert_not_called()

    def test_all_unusable_originals_return_an_operator_error_without_refresh_or_inference(self):
        for fault in ('missing', 'checksum'):
            with self.subTest(fault=fault), fixture() as (job, recovery):
                for path in recovery[0].glob('*.png'):
                    if fault == 'missing': path.unlink()
                    else: path.write_bytes(b'damaged')
                running, gpu = service()
                for _ in range(2):
                    with patch.object(handler, 'get_service', return_value=running): result = handler.handler(job)
                    self.assertIn('No usable saved originals', result['error'])
                    self.assertNotIn('refresh_worker', result)
                    self.assertNotIn('images', result)
                gpu.assert_not_called()

    def test_request_model_seed_and_manifest_identity_fail_closed_without_refresh(self):
        for fault in ('request', 'model', 'resolved-seed', 'foreign-seed', 'duplicate-seed', 'json'):
            with self.subTest(fault=fault), fixture() as (job, recovery):
                directory, manifest = recovery
                if fault == 'request': job['input']['prompt'] = 'another request'
                if fault == 'model': manifest['model']['revision'] = 'another model'
                if fault == 'resolved-seed': manifest['resolved_seed'] = 43
                if fault == 'foreign-seed': manifest['images'][0]['seed'] = 99
                if fault == 'duplicate-seed': manifest['images'][1]['seed'] = 42
                atomic_write(directory / 'manifest.json', b'{' if fault == 'json' else json.dumps(manifest).encode())
                running, gpu = service()
                with patch.object(handler, 'get_service', return_value=running): result = handler.handler(job)
                self.assertIn('error', result); self.assertNotIn('images', result); self.assertNotIn('refresh_worker', result)
                gpu.assert_not_called()

    def test_loaded_copies_close_on_success_and_cancellation(self):
        for cancelled in (False, True):
            with self.subTest(cancelled=cancelled), fixture() as (job, _):
                loaded = []; stop = threading.Event()
                def load(*args, **kwargs):
                    result = read_originals(*args, **kwargs)
                    loaded.extend(image for image, _ in result[0])
                    if cancelled: stop.set()
                    return result
                running, gpu = service()
                with patch('qwen_worker.service.read_originals', side_effect=load):
                    if cancelled:
                        with self.assertRaises(GenerationStopped): running.handle(job, stop_event=stop)
                    else: running.handle(job)
                self.assertEqual(len(loaded), 3)
                for image in loaded:
                    with self.assertRaises(ValueError): image.getpixel((0, 0))
                gpu.assert_not_called()

    def test_metadata_commit_error_does_not_refresh_an_otherwise_healthy_worker(self):
        with fixture() as (job, recovery):
            manifest = recovery[1]; del manifest['model']
            atomic_write(recovery[0] / 'manifest.json', json.dumps(manifest).encode())
            running, gpu = service()
            with patch('qwen_worker.service.atomic_write', side_effect=OSError('Fixture filesystem error')), \
                 patch.object(handler, 'get_service', return_value=running): result = handler.handler(job)
            self.assertIn('metadata could not be committed', result['error']); self.assertNotIn('refresh_worker', result)
            gpu.assert_not_called()
