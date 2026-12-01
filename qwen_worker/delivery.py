"""Version-pinned final-result delivery with optional persisted 413 recovery."""
import asyncio
import hashlib
import io
import fcntl
import json
import logging
import os
from pathlib import Path

from aiohttp import ClientResponseError
from PIL import Image
from qwen_worker.recovery import atomic_write, open_job
from qwen_worker.requests import GenerationRequest
from qwen_worker.transport import fit_output

logger = logging.getLogger(__name__)


def install_delivery_adapter():
    import importlib.metadata
    from runpod.serverless.modules import rp_http, rp_job
    if importlib.metadata.version('runpod') != '1.12.0':
        raise RuntimeError('Result delivery adapter requires runpod==1.12.0')
    if getattr(rp_job.send_result, '_qwen_delivery', False):
        return
    original = rp_job.send_result

    async def send(session, data, job, is_stream=False):
        if is_stream or not isinstance(data.get('output'), dict) or not data['output'].get('images'):
            return await original(session, data, job, is_stream=is_stream)
        # Pin the original SDK callback semantics, while letting status errors reach us.
        url = rp_http.JOB_DONE_URL_TEMPLATE.replace('$RUNPOD_POD_ID', rp_http.WORKER_ID).replace('$ID', job['id']) + '&isStream=false'
        body = json.dumps(data, ensure_ascii=False)
        directory = None
        enabled = os.environ.get('QWEN_REPACK_ON_413', 'false').lower() == 'true'
        if os.environ.get('QWEN_RECOVERY_DIR'):
            directory = Path(os.environ['QWEN_RECOVERY_DIR']) / hashlib.sha256(job['id'].encode()).hexdigest()
        # Hold the per-job filesystem lock outside the event loop for the whole delivery.
        lock = None
        try:
            if directory:
                directory.parent.mkdir(parents=True, exist_ok=True)
                lock = (directory.parent / (directory.name + '.lock')).open('a+')
                while True:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        await asyncio.sleep(.05)
            state = directory / 'delivery.json' if directory else None
            if state and state.exists():
                open_job(job)  # Validate request identity before replaying saved bytes.
                record = json.loads(state.read_text())
                if record.get('job_id') != job['id']:
                    raise RuntimeError('Delivery state job mismatch')
                body = (directory / 'delivery-body.json').read_text()
                if hashlib.sha256(body.encode()).hexdigest() != record['sha256']:
                    raise RuntimeError('Delivery payload checksum failed')
            headers = dict(session.headers)
            headers['X-Request-ID'] = job['id']
            from aiohttp_retry import RetryClient
            from aiohttp import ClientConnectionError, ServerTimeoutError
            from aiohttp_retry import FibonacciRetry

            async def transmit(payload):
                retry = FibonacciRetry(attempts=3, exceptions={ClientConnectionError, ServerTimeoutError, asyncio.TimeoutError})
                client = RetryClient(client_session=session, retry_options=retry)
                async with client.post(url, data=payload, headers={**headers, 'Content-Type': 'application/x-www-form-urlencoded', 'charset': 'utf-8'}, raise_for_status=True) as response:
                    await response.text()
                logger.info('[JOB %s] RunPod acknowledged result upload (%d bytes)', job['id'], len(payload.encode()))

            try:
                await transmit(body)
            except ClientResponseError as error:
                if error.status != 413 or not enabled or not directory or (state and state.exists()):
                    raise
                def repack():
                    recovery = open_job(job)
                    _, manifest = recovery
                    identity = manifest.get('model')
                    if identity and identity != {'id': data['output'].get('model'), 'revision': data['output'].get('revision')}:
                        raise ValueError('Recovery model differs from delivery')
                    request = GenerationRequest.parse(job['input'])
                    from dataclasses import replace
                    request = replace(request, seed=manifest['resolved_seed'])
                    frames = []
                    try:
                        for image in manifest['images']:
                            if image['file'] != str(image['seed']) + '.png':
                                raise ValueError('Unexpected recovery filename')
                            pixels = (directory / image['file']).read_bytes()
                            if hashlib.sha256(pixels).hexdigest() != image['sha256']:
                                raise ValueError('Recovery image checksum failed')
                            with Image.open(io.BytesIO(pixels)) as decoded:
                                frames.append((decoded.copy(), image['seed']))
                        if not frames:
                            raise ValueError('No saved originals available for repacking')
                        envelope = json.loads(body)
                        output = envelope['output']
                        from qwen_worker.images import encode_image
                        output['images'] = [encode_image(image, request.output_format, request.quality, seed) for image, seed in frames]
                        output_budget = min(5_000_000, int(len(body.encode()) * .75))
                        outer = len(json.dumps({**envelope, 'output': {}}, ensure_ascii=False).encode()) - 2
                        fit_output(output, frames, request, output_budget-outer)
                        smaller = json.dumps(envelope, ensure_ascii=False)
                        if len(smaller.encode()) > output_budget:
                            raise ValueError('Replacement exceeds wire budget')
                        # The state is the atomic commit point for the immutable payload.
                        atomic_write(directory / 'delivery-body.json', smaller.encode())
                        atomic_write(state, json.dumps({'job_id': job['id'], 'sha256': hashlib.sha256(smaller.encode()).hexdigest(), 'wire_bytes': len(smaller.encode()), 'status': 'ready'}).encode())
                        return smaller
                    finally:
                        for image, _ in frames:
                            image.close()
                packing = asyncio.create_task(asyncio.to_thread(repack))
                try:
                    body = await asyncio.shield(packing)
                except asyncio.CancelledError:
                    # Finish filesystem work before releasing its lock.
                    while not packing.done():
                        try:
                            await asyncio.shield(packing)
                        except asyncio.CancelledError:
                            continue
                        except Exception:
                            break
                    if not packing.cancelled():
                        packing.exception()
                    raise
                await transmit(body)
            if state and state.exists():
                record = json.loads(state.read_text())
                record['status'] = 'acknowledged'
                atomic_write(state, json.dumps(record).encode())
        except asyncio.CancelledError:
            raise
        except Exception as error:
            if directory and (directory / 'delivery.json').exists():
                try:
                    record = json.loads((directory / 'delivery.json').read_text())
                    record['status'] = 'rejected' if isinstance(error, ClientResponseError) else 'uncertain'
                    record['http_status'] = error.status if isinstance(error, ClientResponseError) else None
                    atomic_write(directory / 'delivery.json', json.dumps(record).encode())
                except (OSError, ValueError):
                    logger.exception('[JOB %s] Could not record delivery failure', job['id'])
            logger.exception('[JOB %s] Result delivery failed; check original job and recovery volume', job['id'])
        finally:
            if lock:
                lock.close()
    send._qwen_delivery = True
    rp_job.send_result = send
