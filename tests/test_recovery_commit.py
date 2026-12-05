"""Recovery promises must refer to committed records, including after fsync faults."""
import errno
import io
import json
import os
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
from qwen_worker import recovery
from qwen_worker.config import Settings
from qwen_worker.service import ImageService


class RecoveryCommitTests(unittest.TestCase):
    def test_failed_manifest_never_promises_saved_and_replay_adopts_without_inference(self):
        for count in (1, 2):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as root, \
                    patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}):
                calls = []
                def pipeline(*, generator, **kwargs):
                    calls.append(generator)
                    seeds = generator if isinstance(generator, list) else [generator]
                    return SimpleNamespace(images=[Image.new('RGB', (256, 256), (seed, 0, 0)) for seed in seeds])
                job = {'id': 'manifest-fault', 'input': {
                    'prompt': 'fixture', 'width': 256, 'height': 256, 'seed': 42, 'num_images': count,
                }}
                actual_write = recovery.atomic_write
                def fail_last_manifest(path, data):
                    if path.name == 'manifest.json' and len(json.loads(data).get('images', [])) == count:
                        raise OSError(errno.ENOSPC, 'fixture manifest commit failed')
                    actual_write(path, data)
                service = ImageService(pipeline, int, Settings())
                with patch.object(recovery, 'atomic_write', side_effect=fail_last_manifest), \
                        self.assertLogs('qwen_worker.service', level='ERROR'):
                    result = service.handle(job)
                rows = result['delivery']['seeds']
                self.assertFalse(rows[-1]['recovery_saved'])
                self.assertEqual(len(result['images']), count)
                self.assertTrue(any('Recovery storage failed' in warning for warning in result['delivery']['warnings']))
                import hashlib
                directory = Path(root) / hashlib.sha256(job['id'].encode()).hexdigest()
                self.assertEqual(len(json.loads((directory / 'manifest.json').read_text())['images']), count - 1)
                saved_pixels = (directory / f'{41 + count}.png').read_bytes()
                # A new service, not the first service's in-memory manifest, adopts
                # the checksum/identity-validated journal before scheduling work.
                replay = ImageService(pipeline, int, Settings()).handle(job)
                self.assertEqual(len(calls), 1)
                self.assertEqual(len(replay['images']), count)
                self.assertTrue(all(row['recovery_saved'] for row in replay['delivery']['seeds']))
                self.assertEqual((directory / f'{41 + count}.png').read_bytes(), saved_pixels)

    def test_failed_rename_or_directory_fsync_does_not_publish_in_memory(self):
        for after_replace in (False, True):
            with self.subTest(after_replace=after_replace), tempfile.TemporaryDirectory() as root, \
                    patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}):
                record = recovery.open_job({'id': 'commit', 'input': {}})
                directory, manifest = record
                image = Image.new('RGB', (256, 256), 'blue')
                real_replace, real_fsync = os.replace, os.fsync
                writing_manifest = False
                def replace(source, target):
                    nonlocal writing_manifest
                    writing_manifest = Path(target).name == 'manifest.json'
                    if writing_manifest and not after_replace:
                        raise OSError(errno.ENOSPC, 'fixture rename failed')
                    return real_replace(source, target)
                def fsync(fd):
                    if after_replace and writing_manifest and stat.S_ISDIR(os.fstat(fd).st_mode):
                        raise OSError(errno.EIO, 'fixture manifest directory fsync failed')
                    return real_fsync(fd)
                with patch.object(recovery.os, 'replace', side_effect=replace), \
                        patch.object(recovery.os, 'fsync', side_effect=fsync), self.assertRaises(OSError):
                    recovery.save_image(record, image, 42)
                self.assertEqual(manifest['images'], [])
                self.assertEqual(len(json.loads((directory / 'manifest.json').read_text())['images']), int(after_replace))
                with Image.open(io.BytesIO((directory / '42.png').read_bytes())) as decoded:
                    decoded.load()
                    self.assertEqual(decoded.size, (256, 256))

    def test_adoption_rejects_another_request_or_modified_pixels(self):
        for fault in ('identity', 'pixels'):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as root, \
                    patch.dict(os.environ, {'QWEN_RECOVERY_DIR': root}):
                job = {'id': 'adopt', 'input': {'prompt': 'fixture', 'width': 256, 'height': 256, 'seed': 42}}
                record = recovery.open_job(job)
                record[1].update(model={'id': Settings().model_id, 'revision': Settings().model_revision}, resolved_seed=42)
                recovery.atomic_write(record[0] / 'manifest.json', json.dumps(record[1]).encode())
                recovery.save_image(record, Image.new('RGB', (256, 256)), 42)
                original = json.loads((record[0] / 'manifest.json').read_text())
                original['images'] = []
                recovery.atomic_write(record[0] / 'manifest.json', json.dumps(original).encode())
                if fault == 'identity':
                    path = record[0] / '42.image.json'
                    journal = json.loads(path.read_text())
                    journal['request_sha256'] = 'not-this-request'
                    path.write_text(json.dumps(journal))
                else:
                    (record[0] / '42.png').write_bytes(b'not the original')
                with self.assertLogs('qwen_worker.recovery', level='WARNING'):
                    self.assertEqual(recovery.open_job(job)[1]['images'], [])


if __name__ == '__main__':
    unittest.main()
