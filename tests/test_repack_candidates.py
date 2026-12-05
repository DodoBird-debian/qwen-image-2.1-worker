"""Retained inline pixels participate in 413 fitting even without durable originals."""
import base64
from contextlib import redirect_stdout
import copy
import io
import json
import os
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from aiohttp import ClientResponseError
from PIL import Image
from runpod.serverless.modules import rp_job
from qwen_worker.config import Settings
from qwen_worker.delivery import install_delivery_adapter
from qwen_worker.images import encode_image
from qwen_worker.outbox import load_delivery
from qwen_worker.recovery import open_job, save_image
from qwen_worker.repack import repack_candidates
from qwen_worker.service import ImageService


class RepackCandidateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        env = patch.dict(os.environ, {'QWEN_RECOVERY_DIR': self.temp.name})
        env.start()
        self.addCleanup(env.stop)
        self.job = {'id': 'union', 'input': {'prompt': 'fixture', 'seed': 42, 'num_images': 2,
                                           'width': 256, 'height': 256}}
        self.recovery = open_job(self.job)
        self.recovery[1].update(resolved_seed=42, model={'id': 'fixture', 'revision': 'one'})
        self.images = [Image.new('RGB', (256, 256), color) for color in ('red', 'blue')]
        self.addCleanup(lambda: [image.close() for image in self.images])
        self.output = {'model': 'fixture', 'revision': 'one',
                       'images': [encode_image(image, 'png', 95, seed) for image, seed in zip(self.images, (42, 43))],
                       'delivery': {'seeds': [{'seed': str(seed), 'generated': True, 'returned': True,
                                              'recovery_saved': True} for seed in (42, 43)]}}

    def test_union_prefers_original_pixels_but_retains_existing_lossy_encodings(self):
        for image, seed in zip(self.images, (42, 43)):
            save_image(self.recovery, image, seed)
        entry = encode_image(Image.new('RGB', (256, 256), 'green'), 'jpeg', 30, 42)
        self.output['images'][0] = entry
        with repack_candidates(self.job, self.recovery, self.output) as (_, frames):
            self.assertEqual(dict((seed, image.getpixel((0, 0))) for image, seed in frames),
                             {42: (255, 0, 0), 43: (0, 0, 255)})
            self.assertIs(self.output['images'][0], entry)
            self.assertTrue(all(row['recovery_saved'] for row in self.output['delivery']['seeds']))

    def test_inline_fallback_handles_missing_corrupt_and_absent_originals(self):
        for fault in ('missing', 'checksum', 'bad-png', 'absent'):
            with self.subTest(fault=fault):
                self.recovery[1]['images'] = []
                save_image(self.recovery, self.images[0], 42)
                save_image(self.recovery, self.images[1], 43)
                path = self.recovery[0] / '43.png'
                if fault == 'missing': path.unlink()
                if fault in ('checksum', 'bad-png'):
                    path.write_bytes(b'damaged')
                    if fault == 'bad-png':
                        import hashlib
                        self.recovery[1]['images'][1]['sha256'] = hashlib.sha256(b'damaged').hexdigest()
                if fault == 'absent': self.recovery[1]['images'] = []
                output = copy.deepcopy(self.output)
                with repack_candidates(self.job, self.recovery, output) as (_, frames):
                    self.assertEqual({seed for _, seed in frames}, {42, 43})
                    self.assertEqual(output['delivery']['seeds'][1]['recovery_saved'], False)
                    self.assertEqual(output['delivery']['seeds'][0]['recovery_saved'], fault != 'absent')

    def test_invalid_inline_never_silently_removes_an_unsaved_sibling(self):
        for fault in ('base64', 'dimensions', 'pixels', 'mime', 'count', 'duplicate', 'foreign-seed', 'animation'):
            with self.subTest(fault=fault):
                output = copy.deepcopy(self.output)
                if fault == 'base64': output['images'][1]['image_base64'] = '?'
                if fault == 'dimensions': output['images'][1]['width'] = 4096
                if fault == 'pixels': output['images'][1]['height'] = 128
                if fault == 'mime': output['images'][1]['mime_type'] = 'image/jpeg'
                if fault == 'count': output['images'].append(copy.deepcopy(output['images'][0]))
                if fault == 'duplicate': output['images'][1]['seed'] = 42
                if fault == 'foreign-seed': output['images'][1]['seed'] = 99
                if fault == 'animation':
                    encoded = io.BytesIO()
                    self.images[0].save(encoded, format='PNG', save_all=True, append_images=[self.images[1]], duration=100)
                    output['images'][1]['image_base64'] = base64.b64encode(encoded.getvalue()).decode()
                with self.assertRaises(ValueError), repack_candidates(self.job, self.recovery, output):
                    self.fail('Invalid inline output was adopted')

    def test_unusable_inline_encoding_can_be_rebuilt_from_verified_original_pixels(self):
        save_image(self.recovery, self.images[1], 43)
        self.output['images'][1]['image_base64'] = '?'
        with repack_candidates(self.job, self.recovery, self.output) as (_, frames):
            self.assertEqual({seed for _, seed in frames}, {42, 43})
            self.assertEqual([entry['seed'] for entry in self.output['images']], [42])


class RepackUploadTests(unittest.IsolatedAsyncioTestCase):
    async def test_first_middle_last_or_all_original_save_failures_keep_all_fitting_inline_siblings(self):
        for failed in ({42}, {43}, {44}, {42, 43, 44}):
            with self.subTest(failed=failed), tempfile.TemporaryDirectory() as root, \
                    patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root, 'QWEN_REPACK_ON_413': 'true'}), \
                    patch('qwen_worker.service.logger.exception'), redirect_stdout(io.StringIO()):
                calls, bodies = [], []
                def pipeline(*, generator, **kwargs):
                    calls.append(generator)
                    seeds = generator if isinstance(generator, list) else [generator]
                    return SimpleNamespace(images=[Image.frombytes('RGB', (512, 512),
                        random.Random(seed).randbytes(512 * 512 * 3)) for seed in seeds])
                def save(recovery, image, seed):
                    if seed in failed: raise OSError('Fixture original save failed')
                    save_image(recovery, image, seed)
                service = ImageService(pipeline, int, Settings())
                job = {'id': 'partial-save', 'input': {'prompt': 'fixture', 'seed': 42,
                                                      'width': 512, 'height': 512, 'num_images': 3}}
                with patch('qwen_worker.service.save_image', side_effect=save):
                    original = service.handle(job)
                count = len(calls)
                self.assertEqual([entry['seed'] for entry in original['images']], [42, 43, 44])
                async def request(method, url, *, data, **kwargs):
                    bodies.append(data)
                    limit = int(len(bodies[0].encode()) * .8)
                    def status():
                        if len(data.encode()) > limit:
                            raise ClientResponseError(SimpleNamespace(real_url=url), (), status=413)
                    return SimpleNamespace(status=413 if len(data.encode()) > limit else 200, method=method,
                        closed=True, text=AsyncMock(return_value='OK'), raise_for_status=status)
                install_delivery_adapter()
                session = SimpleNamespace(headers={}, request=request)
                await rp_job.send_result(session, {'output': original}, job)
                self.assertEqual(len(bodies), 2)
                accepted = json.loads(bodies[-1])['output']
                self.assertEqual([entry['seed'] for entry in accepted['images']], [42, 43, 44])
                self.assertLessEqual(len(bodies[-1].encode()), int(len(bodies[0].encode()) * .75))
                self.assertEqual({int(row['seed']) for row in accepted['delivery']['seeds'] if row['recovery_saved']},
                                 {42, 43, 44} - failed)
                for entry in accepted['images']:
                    with Image.open(io.BytesIO(base64.b64decode(entry['image_base64']))) as image:
                        image.load()
                        self.assertEqual(image.size, (entry['width'], entry['height']))
                self.assertEqual(load_delivery(job)[1], bodies[-1])
                self.assertEqual(service.handle(job), accepted)
                await rp_job.send_result(session, {'output': accepted}, job)
                self.assertEqual(bodies[-1], bodies[-2])
                self.assertEqual(len(calls), count)

    async def test_failed_replacement_commit_keeps_all_original_inline_bytes_replayable(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ,
                {'QWEN_RECOVERY_DIR': root, 'QWEN_REPACK_ON_413': 'true'}), \
                patch('qwen_worker.delivery.logger.exception'), redirect_stdout(io.StringIO()):
            job = {'id': 'commit', 'input': {'prompt': 'fixture', 'seed': 42, 'width': 512, 'height': 512}}
            service = ImageService(lambda **kwargs: SimpleNamespace(images=[Image.frombytes('RGB', (512, 512),
                random.Random(42).randbytes(512 * 512 * 3))]), int, Settings())
            original = {'output': service.handle(job)}
            async def request(method, url, *, data, **kwargs):
                raise ClientResponseError(SimpleNamespace(real_url=url), (), status=413)
            from qwen_worker.delivery import DeliveryFailure
            from qwen_worker.outbox import save_delivery
            replacement_commits = []
            def commit(job, body, **kwargs):
                if kwargs.get('repacked'):
                    replacement_commits.append(True)
                    raise OSError('Fixture replacement commit failed')
                return save_delivery(job, body, **kwargs)
            install_delivery_adapter()
            with patch('qwen_worker.delivery.save_delivery', side_effect=commit), self.assertRaises(DeliveryFailure):
                await rp_job.send_result(SimpleNamespace(headers={}, request=request), original, job)
            self.assertEqual(load_delivery(job)[2], original)
            self.assertEqual(replacement_commits, [True])
