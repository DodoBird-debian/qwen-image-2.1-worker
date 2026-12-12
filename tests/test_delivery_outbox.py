"""Final-result failures must retain bytes and must never repeat model execution."""
import asyncio
from contextlib import redirect_stdout
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from aiohttp import ClientConnectionError, ClientResponseError
from aiohttp_retry import FibonacciRetry
from PIL import Image
from runpod.serverless.modules import rp_job, rp_scale

from qwen_worker.config import Settings
from qwen_worker.delivery import DeliveryFailure, install_delivery_adapter
from qwen_worker.outbox import load_delivery, prepare_delivery_storage, save_delivery
from qwen_worker.service import ImageService


class DeliveryOutboxTests(unittest.IsolatedAsyncioTestCase):
    async def test_exhaustion_is_explicit_and_retains_identical_envelope(self):
        for failure in ('connection', 503, 403):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as root, \
                    patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}), \
                    patch.object(FibonacciRetry, 'get_timeout', return_value=0), \
                    patch('qwen_worker.delivery.logger.exception'):
                install_delivery_adapter()
                job = {'id': 'failed-upload', 'input': {'prompt': 'fixture', 'seed': 42}}
                payload = {'output': {'images': [{'seed': 42, 'image_base64': 'Zg=='}]}}
                attempts = []

                async def request(method, url, *, data, **kwargs):
                    attempts.append(data)
                    if failure == 'connection':
                        raise ClientConnectionError('fixture disconnect')
                    def reject():
                        raise ClientResponseError(SimpleNamespace(real_url=url), (), status=failure)
                    return SimpleNamespace(status=failure, method=method, closed=True,
                                           text=AsyncMock(return_value=''), raise_for_status=reject)

                with self.assertRaises(DeliveryFailure) as caught:
                    await rp_job.send_result(SimpleNamespace(headers={}, request=request), payload, job)
                self.assertEqual(caught.exception.retryable, failure != 403)
                self.assertTrue(caught.exception.durable)
                self.assertEqual(len(attempts), 1 if failure == 403 else 3)
                record, body, saved = load_delivery(job)
                self.assertEqual(saved, payload)
                self.assertTrue(all(attempt == body for attempt in attempts))
                self.assertEqual(record['status'], 'rejected' if failure == 403 else 'uncertain')

    async def test_real_scaler_supervises_delivery_without_reentering_handler(self):
        for accepted_before_disconnect in (False, True):
            with self.subTest(accepted_before_disconnect=accepted_before_disconnect), tempfile.TemporaryDirectory() as root, \
                    patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}), \
                    patch.object(FibonacciRetry, 'get_timeout', return_value=0), \
                    patch('qwen_worker.delivery.retry_delay', new=AsyncMock()) as delay, \
                    patch('qwen_worker.delivery.logger.exception'), redirect_stdout(io.StringIO()):
                install_delivery_adapter()
                calls, bodies, accepted = [], [], []
                service = ImageService(lambda **kwargs: (calls.append(kwargs['generator']) or
                    SimpleNamespace(images=[Image.new('RGB', (256, 256), 'red')])), int, Settings())
                job = {'id': 'supervised', 'input': {'prompt': 'fixture', 'width': 256, 'height': 256, 'seed': 42}}

                async def request(method, url, *, data, **kwargs):
                    bodies.append(data)
                    if len(bodies) <= 3:
                        if accepted_before_disconnect:
                            accepted.append(data)
                        raise ClientConnectionError('fixture disconnect')
                    accepted.append(data)
                    return SimpleNamespace(status=200, method=method, closed=True,
                                           text=AsyncMock(return_value='OK'), raise_for_status=lambda: None)

                handled = []
                def handle_once(record):
                    handled.append(record['id'])
                    return service.handle(record)
                scaler = rp_scale.JobScaler({'handler': handle_once})
                await scaler.jobs_handler(SimpleNamespace(headers={}, request=request), scaler.config, job)
                # The result cache can hide a second handler entry by avoiding
                # pipeline execution. Count the handler itself as well as GPU work.
                self.assertEqual(handled, ['supervised'])
                self.assertEqual(calls, [42])
                self.assertEqual(len(bodies), 4)
                self.assertEqual(len(set(bodies)), 1)
                delay.assert_awaited_once()
                self.assertEqual(load_delivery(job)[0]['status'], 'acknowledged')

    async def test_cancellation_while_waiting_to_retry_leaves_replayable_bytes(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}), \
                patch.object(FibonacciRetry, 'get_timeout', return_value=0), \
                patch('qwen_worker.delivery.logger.exception'), redirect_stdout(io.StringIO()):
            install_delivery_adapter()
            waiting = asyncio.Event()
            async def delay(attempt):
                waiting.set()
                await asyncio.Future()
            async def request(*args, **kwargs):
                raise ClientConnectionError('fixture disconnect')
            calls = []
            def callback(job):
                calls.append(1)
                return {'images': [{'seed': 42}]}
            job = {'id': 'cancel-supervisor', 'input': {'prompt': 'fixture'}}
            scaler = rp_scale.JobScaler({'handler': callback})
            with patch('qwen_worker.delivery.retry_delay', side_effect=delay):
                task = asyncio.create_task(scaler.jobs_handler(SimpleNamespace(headers={}, request=request), scaler.config, job))
                await asyncio.wait_for(waiting.wait(), 3)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            self.assertEqual(calls, [1])
            self.assertEqual(load_delivery(job)[0]['status'], 'uncertain')

    async def test_one_failed_outbox_commit_retries_storage_without_repeating_handler(self):
        from qwen_worker.outbox import atomic_write
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}), \
                patch('qwen_worker.delivery.retry_delay', new=AsyncMock()), \
                patch('qwen_worker.delivery.logger.exception'), redirect_stdout(io.StringIO()):
            install_delivery_adapter()
            calls, uploads = [], []
            failures = 0
            def commit(path, data):
                nonlocal failures
                if path.name.startswith('delivery-') and not failures:
                    failures += 1
                    raise OSError('fixture: temporary outbox write failure')
                atomic_write(path, data)
            def callback(job):
                calls.append(1)
                return {'images': [{'seed': 42}]}
            async def request(method, url, *, data, **kwargs):
                uploads.append(data)
                return SimpleNamespace(status=200, method=method, closed=True,
                                       text=AsyncMock(return_value='OK'), raise_for_status=lambda: None)
            job = {'id': 'storage-retry', 'input': {'prompt': 'fixture'}}
            scaler = rp_scale.JobScaler({'handler': callback})
            with patch('qwen_worker.outbox.atomic_write', side_effect=commit):
                await scaler.jobs_handler(SimpleNamespace(headers={}, request=request), scaler.config, job)
            self.assertEqual((len(calls), len(uploads), failures), (1, 1, 1))
            self.assertEqual(load_delivery(job)[0]['status'], 'acknowledged')

    def test_storage_configuration_is_checked_before_serving(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {}, clear=True), \
                patch('qwen_worker.outbox.DEFAULT_ROOT', Path(root) / 'absent' / 'recovery'), \
                patch('qwen_worker.outbox.FALLBACK_ROOT', Path(root) / 'fallback-recovery'):
            fallback = Path(root) / 'fallback-recovery'
            self.assertEqual(prepare_delivery_storage(), fallback)
            self.assertEqual(os.environ.get('QWEN_RECOVERY_DIR'), str(fallback))
            self.assertEqual(list(fallback.iterdir()), [])
            os.environ['QWEN_RECOVERY_DIR'] = str(Path(root) / 'private-recovery')
            self.assertEqual(prepare_delivery_storage(), Path(root) / 'private-recovery')
            self.assertEqual(list((Path(root) / 'private-recovery').iterdir()), [])

    def test_corrupt_payload_and_model_mismatch_are_rejected(self):
        from qwen_worker.recovery import open_job, atomic_write
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}):
            job = {'id': 'integrity', 'input': {'prompt': 'fixture'}}
            directory, manifest = open_job(job)
            manifest['model'] = {'id': 'fixture-model', 'revision': 'revision-a'}
            atomic_write(directory / 'manifest.json', json.dumps(manifest).encode())
            envelope = {'output': {'model': 'fixture-model', 'revision': 'revision-a', 'images': [{'seed': 42}]}}
            body = json.dumps(envelope)
            state = save_delivery(job, body)
            path = directory / state['body_file']
            path.write_text(body + ' ')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                load_delivery(job)
            path.write_text(body)
            manifest['model']['revision'] = 'revision-b'
            atomic_write(directory / 'manifest.json', json.dumps(manifest).encode())
            with self.assertRaisesRegex(ValueError, 'model differs'):
                load_delivery(job)

    def test_interrupted_replacement_keeps_previous_commit_readable(self):
        from qwen_worker.outbox import atomic_write
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}):
            job = {'id': 'replace', 'input': {'prompt': 'fixture'}}
            original = json.dumps({'output': {'images': [{'seed': 42, 'quality': 'original'}]}})
            replacement = json.dumps({'output': {'images': [{'seed': 42, 'quality': 'smaller'}]}})
            save_delivery(job, original)
            def fail_commit(path, data):
                if path.name == 'delivery.json':
                    raise OSError('fixture: state commit failed')
                atomic_write(path, data)
            with patch('qwen_worker.outbox.atomic_write', side_effect=fail_commit), self.assertRaises(OSError):
                save_delivery(job, replacement, repacked=True)
            self.assertEqual(load_delivery(job)[1], original)

    def test_every_committed_state_bypasses_all_gpu_work_without_reusing_process_health(self):
        from qwen_worker.outbox import delivery_status
        from qwen_worker.recovery import open_job
        for status in ('ready', 'sending', 'uncertain', 'rejected', 'acknowledged'):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as root, \
                    patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}):
                job = {'id': 'all-states', 'input': {'prompt': 'fixture', 'seed': 42, 'width': 256, 'height': 256}}
                settings = Settings()
                output = {'model': settings.model_id, 'revision': settings.model_revision, 'images': [{'seed': 42}],
                          'delivery': {'partial': True, 'seeds': [{'seed': '43', 'generated': False}]}}
                body = json.dumps({'output': output, 'stopPod': True})
                save_delivery(job, body)
                delivery_status(open_job(job)[0], status)
                fail = lambda *a, **kw: self.fail('Committed replay touched GPU/reference preparation')
                service = ImageService(fail, fail, settings, memory_budget=fail)
                with patch('qwen_worker.service.decode_images', side_effect=fail):
                    replay = service.handle(job)
                self.assertEqual(replay, output)
                self.assertNotIn('refresh_worker', replay)
                self.assertEqual(load_delivery(job)[1], body)
                self.assertTrue(load_delivery(job)[2]['stopPod'])

    def test_corrupt_committed_delivery_fails_closed_as_a_recovery_error(self):
        from qwen_worker.recovery import RecoveryError, open_job
        for damage in ('checksum', 'request', 'json', 'body-missing'):
            with self.subTest(damage=damage), tempfile.TemporaryDirectory() as root, \
                    patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}):
                job = {'id': 'corrupt-outbox', 'input': {'prompt': 'fixture', 'seed': 42}}
                settings = Settings()
                record = save_delivery(job, json.dumps({'output': {'model': settings.model_id,
                    'revision': settings.model_revision, 'images': [{'seed': 42}]}}))
                directory = open_job(job)[0]
                if damage == 'checksum': record['sha256'] = '0' * 64
                if damage == 'request': record['request_sha256'] = '0' * 64
                if damage == 'body-missing': (directory / record['body_file']).unlink()
                (directory / 'delivery.json').write_text('{' if damage == 'json' else json.dumps(record))
                fail = lambda *a, **kw: self.fail('Corrupt commitment authorized new GPU work')
                service = ImageService(fail, fail, settings, memory_budget=fail)
                with self.assertRaisesRegex(RecoveryError, 'Committed delivery could not be validated'):
                    service.handle(job)

    def test_partial_result_replays_in_fresh_process_before_memory_guard_or_inference(self):
        worker = Path(__file__).resolve().parents[1]
        source = r'''
import asyncio, hashlib, io, json, logging, os, random, sys
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from aiohttp import ClientConnectionError, ClientResponseError
from aiohttp_retry import FibonacciRetry
from PIL import Image
from runpod.serverless.modules import rp_job
from qwen_worker.config import Settings
from qwen_worker.delivery import install_delivery_adapter, DeliveryFailure
from qwen_worker.service import ImageService
from qwen_worker.memory import GIB
logging.disable(logging.CRITICAL)
calls=[]; bodies=[]; gpu_checks=[]
first=sys.argv[1]=='first'
def pipeline(*,generator,**kwargs):
    calls.append(generator)
    if not first: raise AssertionError('replay ran inference')
    if generator==43: raise RuntimeError('later generation pass failed')
    return SimpleNamespace(images=[Image.frombytes('RGB',(256,256),random.Random(generator).randbytes(256*256*3))])
def budget():
    gpu_checks.append('memory')
    return 4*GIB if first else 0
service=ImageService(pipeline,int,Settings(),memory_budget=budget)
job={'id':'restart','input':{'prompt':'fixture','seed':42,'num_images':4,'width':256,'height':256}}
async def request(method,url,*,data,**kwargs):
    bodies.append(data)
    if first:
        if sys.argv[2]=='403' or len(bodies)==1:
            raise ClientResponseError(SimpleNamespace(real_url=url),(),status=int(sys.argv[2]))
        raise ClientConnectionError('fixture: replacement disconnected')
    return SimpleNamespace(status=200,method=method,closed=True,text=AsyncMock(return_value='OK'),raise_for_status=lambda:None)
async def run():
    install_delivery_adapter()
    with redirect_stdout(io.StringIO()), patch.object(FibonacciRetry,'get_timeout',return_value=0):
        try: await rp_job.handle_job(SimpleNamespace(headers={},request=request),{'handler':service.handle},job)
        except DeliveryFailure:
            if not first: raise
    envelope=json.loads(bodies[-1]); output=envelope.get('output')
    print(json.dumps({'calls':calls,'gpu_checks':gpu_checks,'envelope':envelope,
                      'seeds':[i['seed'] for i in output['images']] if isinstance(output,dict) and 'images' in output else None,
                      'sha256':hashlib.sha256(bodies[-1].encode()).hexdigest()}))
asyncio.run(run())
'''
        for rejection in ('403', '413'):
            with self.subTest(rejection=rejection), tempfile.TemporaryDirectory() as root:
                env = {**os.environ, 'QWEN_RECOVERY_DIR': root, 'QWEN_REPACK_ON_413': 'true', 'PYTHONDONTWRITEBYTECODE': '1'}
                rows = []
                for phase in ('first', 'replay'):
                    child = subprocess.run([sys.executable, '-c', source, phase, rejection], cwd=worker, env=env,
                                           capture_output=True, text=True, timeout=20)
                    self.assertEqual(child.returncode, 0, child.stderr)
                    rows.append(json.loads(child.stdout))
                self.assertEqual(rows[0]['calls'], [42, 43])
                self.assertEqual(rows[1]['gpu_checks'], [], 'Committed replay must bypass memory admission before the SDK callback')
                self.assertIn('output', rows[1]['envelope'], 'Replay must deliver the committed output envelope')
                self.assertEqual(rows[1]['calls'], [])
                self.assertEqual(rows[1]['seeds'], [42])
                self.assertEqual(rows[0]['sha256'], rows[1]['sha256'])
                wrong = {'id': 'restart', 'input': {'prompt': 'different'}}
                with patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}), self.assertRaisesRegex(ValueError, 'different input'):
                    load_delivery(wrong)


if __name__ == '__main__':
    unittest.main()
