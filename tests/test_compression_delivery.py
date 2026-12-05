import asyncio
import fcntl
import hashlib
import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from aiohttp import ClientResponseError
from PIL import Image
from runpod.serverless.modules import rp_job
from qwen_worker.delivery import DeliveryFailure, install_delivery_adapter
from qwen_worker.config import Settings
from qwen_worker.service import ImageService
from qwen_worker.images import encode_image
from qwen_worker.requests import GenerationRequest
from qwen_worker.transport import fit_output, json_bytes


class CompressionTests(unittest.TestCase):
    def test_near_limit_keeps_original_png(self):
        image = Image.new('RGBA', (256,256), (12,34,56,127))
        request = GenerationRequest.parse({'prompt':'fixture','seed':42,'width':256,'height':256})
        original = encode_image(image,'png',95,42)
        result = {'images':[original]}
        fit_output(result,[(image,42)],request,8_000_000)
        budget = json_bytes(result) + 200
        with patch('qwen_worker.transport.encode_image', side_effect=AssertionError('unexpected recompression')):
            fit_output(result,[(image,42)],request,budget)
        self.assertEqual(result['images'][0], original)
        self.assertLessEqual(len(json.dumps(result).encode()),budget)

    def test_encoder_fault_uses_original_and_reports_exact_seeds(self):
        images = [Image.new('RGBA',(256,256),(seed,0,0,127)) for seed in (42,43)]
        service = ImageService(lambda **kw: SimpleNamespace(images=images),int,Settings())
        original = encode_image
        def broken(image,fmt,quality,seed,**kwargs):
            if seed == 43 and not kwargs:
                raise OSError('first encoder failed')
            return original(image,fmt,quality,seed,**kwargs)
        with patch('qwen_worker.service.encode_image',side_effect=broken):
            result=service.handle({'input':{'prompt':'fixture','width':256,'height':256,'num_images':2,'seed':42}})
        self.assertEqual([row['seed'] for row in result['images']],[42,43])
        self.assertTrue(all(row['generated'] and row['returned'] for row in result['delivery']['seeds']))


class DeliveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_upload_releases_job_lock(self):
        entered = asyncio.Event()
        async def send(*args, **kwargs):
            entered.set()
            await asyncio.Future()
        session = SimpleNamespace(headers={}, request=send)
        job = {'id': 'cancel-delivery', 'input': {'prompt': 'fixture', 'seed': 42}}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'QWEN_RECOVERY_DIR': directory}), patch.object(rp_job, 'send_result', rp_job.send_result):
            install_delivery_adapter()
            upload = asyncio.create_task(rp_job.send_result(session, {'output': {'images': [{'seed': 42}]}}, job))
            await asyncio.wait_for(entered.wait(), 3)
            upload.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await upload
            lock_path = Path(directory) / (hashlib.sha256(job['id'].encode()).hexdigest() + '.lock')
            with lock_path.open('a+') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    async def exercise_rejection(self, enabled=True, reject_all=False):
        calls=[]
        bodies=[]
        def pipeline(**kw):
            calls.append(1)
            size=(1024,1024)
            return SimpleNamespace(images=[Image.frombytes('RGBA',size,random.Random(42).randbytes(4*1024*1024))])
        async def send(method,url,*,data,**kw):
            bodies.append(data)
            if len(bodies)==1 or reject_all:
                raise ClientResponseError(SimpleNamespace(real_url=url),(),status=413)
            return SimpleNamespace(status=200,method=method,closed=True,text=AsyncMock(return_value='OK'),raise_for_status=lambda:None)
        session=SimpleNamespace(headers={},request=send)
        job={'id':'size-test','input':{'prompt':'fixture','seed':42,'width':1024,'height':1024}}
        import handler
        service=ImageService(pipeline,int,Settings())
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ,{'QWEN_RECOVERY_DIR':directory,'QWEN_REPACK_ON_413':str(enabled).lower()}), patch.object(handler,'get_service',return_value=service), patch.object(rp_job,'send_result',rp_job.send_result):
            install_delivery_adapter()
            if reject_all or not enabled:
                with self.assertRaises(DeliveryFailure):
                    await rp_job.handle_job(session,{'handler':handler.serverless_handler},job)
            else:
                await rp_job.handle_job(session,{'handler':handler.serverless_handler},job)
            if not enabled:
                self.assertEqual(len(bodies),1)
                self.assertEqual(len(calls),1)
                return
            self.assertEqual(len(bodies),2)
            self.assertLess(len(bodies[1].encode()),len(bodies[0].encode()))
            if reject_all:
                with self.assertRaises(DeliveryFailure):
                    await rp_job.handle_job(session,{'handler':handler.serverless_handler},job)
            else:
                await rp_job.handle_job(session,{'handler':handler.serverless_handler},job)
            self.assertEqual(bodies[1],bodies[2])
            self.assertEqual(len(calls),1)
            output=json.loads(bodies[1])['output']
            self.assertEqual(output['delivery']['seeds'][0]['seed'],'42')
            self.assertTrue(output['delivery']['seeds'][0]['recovery_saved'])

    async def test_413_repackages_once_and_replays_same_bytes(self):
        await self.exercise_rejection()

    async def test_second_413_does_not_start_another_repack(self):
        await self.exercise_rejection(reject_all=True)

    async def test_replacement_requires_explicit_enable(self):
        await self.exercise_rejection(enabled=False)
