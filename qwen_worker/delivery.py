"""Version-pinned final-result outbox and delivery-only retry supervision."""
import asyncio
import hashlib
import fcntl
import json
import logging
import os
from pathlib import Path

from aiohttp import ClientResponseError
from qwen_worker.recovery import open_job
from qwen_worker.repack import repack_candidates
from qwen_worker.transport import fit_output
from qwen_worker.outbox import load_delivery, save_delivery, delivery_status

logger = logging.getLogger(__name__)


class DeliveryFailure(RuntimeError):
    def __init__(self, job_id, payload, retryable, durable=False):
        detail = 'retained for delivery replay' if durable else 'recovery commit has not succeeded'
        super().__init__(f'Result upload not acknowledged for job {job_id}; {detail}')
        self.payload = payload
        self.retryable = retryable
        self.durable = durable


async def retry_delay(attempt):
    await asyncio.sleep(min(30, 2 ** min(attempt, 5)))


def install_delivery_adapter():
    import importlib.metadata
    from runpod.serverless.modules import rp_http, rp_job, rp_scale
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
        body_committed = False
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
            saved = await asyncio.to_thread(load_delivery, job)
            if saved:
                record, body, _ = saved
            else:
                record = await asyncio.to_thread(save_delivery, job, body)
            body_committed = True
            await asyncio.to_thread(delivery_status, directory, 'sending')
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
                if error.status != 413 or not enabled or not directory or record.get('repacked'):
                    raise
                def repack():
                    recovery = open_job(job)
                    envelope = json.loads(body)
                    output = envelope['output']
                    with repack_candidates(job, recovery, output) as (request, frames):
                        if request.delivery_policy == 'strict':
                            raise ValueError('HTTP 413 repacking is disabled under delivery_policy="strict"')
                        output_budget = min(5_000_000, int(len(body.encode()) * .75))
                        outer = len(json.dumps({**envelope, 'output': {}}, ensure_ascii=False).encode()) - 2
                        fit_output(output, frames, request, output_budget-outer)
                        smaller = json.dumps(envelope, ensure_ascii=False)
                        if len(smaller.encode()) > output_budget:
                            raise ValueError('Replacement exceeds wire budget')
                        # The state is the atomic commit point for the immutable payload.
                        save_delivery(job, smaller, repacked=True)
                        return smaller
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
            await asyncio.to_thread(delivery_status, directory, 'acknowledged')
        except asyncio.CancelledError:
            if directory and (directory / 'delivery.json').exists():
                try:
                    delivery_status(directory, 'uncertain')
                except (OSError, ValueError):
                    logger.exception('[JOB %s] Could not retain cancelled upload state', job['id'])
            raise
        except Exception as error:
            from aiohttp import ClientConnectionError, ServerTimeoutError
            retryable = isinstance(error, (ClientConnectionError, ServerTimeoutError, asyncio.TimeoutError, OSError)) or (
                isinstance(error, ClientResponseError) and (error.status in (408, 429) or error.status >= 500))
            if directory and (directory / 'delivery.json').exists():
                try:
                    await asyncio.to_thread(
                        delivery_status, directory, 'uncertain' if retryable else 'rejected',
                        error.status if isinstance(error, ClientResponseError) else None)
                except (OSError, ValueError):
                    logger.exception('[JOB %s] Could not record delivery failure', job['id'])
            logger.exception('[JOB %s] Result delivery failed; check original job and recovery volume', job['id'])
            raise DeliveryFailure(job['id'], data, retryable, body_committed) from error
        finally:
            if lock:
                lock.close()
    send._qwen_delivery = True
    rp_job.send_result = send
    if not getattr(rp_scale.handle_job, '_qwen_delivery_supervisor', False):
        sdk_handle = rp_scale.handle_job

        async def supervise(session, config, job):
            try:
                return await sdk_handle(session, config, job)
            except DeliveryFailure as failure:
                payload = failure.payload
                if not failure.retryable:
                    raise
            attempt = 0
            while True:
                await retry_delay(attempt)
                attempt += 1
                try:
                    # Retry only the final upload. Never call the model handler again.
                    return await rp_job.send_result(session, payload, job)
                except DeliveryFailure as failure:
                    if not failure.retryable:
                        raise
                    payload = failure.payload

        supervise._qwen_delivery_supervisor = True
        rp_scale.handle_job = supervise
