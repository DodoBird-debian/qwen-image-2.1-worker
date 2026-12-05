"""Cancel a duplicate without releasing or waiting for the original owner's lock."""
import asyncio
import fcntl
import hashlib
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import handler
from qwen_worker.recovery import job_lock
from qwen_worker.service import GenerationStopped

JOB = {'id': 'locked-fixture', 'input': {'prompt': 'fixture', 'seed': 42}}


class LockCancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_duplicate_finishes_while_owner_still_holds_lock(self):
        waiting = threading.Event()
        native_flock = fcntl.flock
        calls = []

        def observe(file, mode):
            if mode & fcntl.LOCK_EX:
                waiting.set()
            return native_flock(file, mode)

        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}), \
             patch.object(handler, 'get_service', return_value=SimpleNamespace(handle=lambda *a, **k: calls.append(1))):
            with job_lock(JOB):
                with patch('qwen_worker.recovery.fcntl.flock', side_effect=observe):
                    task = asyncio.create_task(handler.serverless_handler(JOB))
                    try:
                        self.assertTrue(await asyncio.to_thread(waiting.wait, 2))
                        task.cancel(); task.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await asyncio.wait_for(asyncio.shield(task), 2)
                        self.assertTrue(task.cancelled())
                        self.assertEqual(calls, [])
                        lock = Path(root) / (hashlib.sha256(JOB['id'].encode()).hexdigest() + '.lock')
                        with lock.open() as other:
                            with self.assertRaises(BlockingIOError):
                                native_flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    finally:
                        if not task.done():
                            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_uncancelled_duplicate_enters_only_after_release(self):
        waiting = threading.Event(); entered = threading.Event()
        stop = threading.Event(); native_flock = fcntl.flock

        def observe(file, mode):
            if mode & fcntl.LOCK_EX:
                waiting.set()
            return native_flock(file, mode)

        def waiter():
            with job_lock(JOB, stop_event=stop):
                entered.set()

        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}):
            with job_lock(JOB), patch('qwen_worker.recovery.fcntl.flock', side_effect=observe):
                task = asyncio.create_task(asyncio.to_thread(waiter))
                self.assertTrue(await asyncio.to_thread(waiting.wait, 2))
                self.assertFalse(entered.is_set())
            await asyncio.wait_for(task, 2)
            self.assertTrue(entered.is_set())

    async def test_cancel_at_successful_acquisition_unlocks_the_waiter(self):
        stop = threading.Event(); native_flock = fcntl.flock

        def cancel_on_acquisition(file, mode):
            result = native_flock(file, mode)
            if mode & fcntl.LOCK_EX:
                stop.set()
            return result

        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}):
            with patch('qwen_worker.recovery.fcntl.flock', side_effect=cancel_on_acquisition):
                with self.assertRaises(GenerationStopped):
                    with job_lock(JOB, stop_event=stop):
                        self.fail('Cancelled waiter entered the service')
            # A fresh owner can acquire the same inode after the cancelled race.
            with job_lock(JOB, stop_event=threading.Event()):
                pass

    async def test_already_cancelled_call_does_not_open_storage(self):
        stop = threading.Event(); stop.set()
        with patch('qwen_worker.recovery.Path.mkdir', side_effect=AssertionError('Opened storage')):
            with self.assertRaises(GenerationStopped):
                with job_lock(JOB, stop_event=stop):
                    self.fail('Cancelled waiter entered')
