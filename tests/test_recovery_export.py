"""Operator export must retain its snapshot lock until every output is committed."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from PIL import Image
from qwen_worker.recovery import open_job, prune, save_image
from scripts import client


class RecoveryExportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / 'store'
        self.root.mkdir()
        self.destination = Path(temporary.name) / 'export'
        self.environment = patch.dict(os.environ, {'QWEN_RECOVERY_DIR': str(self.root)})
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.job = {'id': 'export-fixture', 'input': {}}
        self.record = open_job(self.job)
        for seed in (42, 43):
            save_image(self.record, Image.new('RGB', (256, 256), (seed, 0, 0)), seed)
        self.directory = self.record[0]
        self.lock = self.root / (self.directory.name + '.lock')
        old = time.time() - 7200
        for path in [*self.directory.iterdir(), self.directory]:
            os.utime(path, (old, old))

    def test_pruning_skips_export_through_final_manifest_then_can_prune(self):
        original_write = client.atomic_write
        written = []
        def export(path, data):
            original_write(path, data)
            written.append(path.name)
            self.assertEqual(prune(self.root, 3600, apply=True), [])
            self.assertTrue((self.directory / '43.png').exists())
            # Other readers can export, but an exclusive writer cannot mutate
            # the manifest at any point, including the final export commit.
            with self.lock.open('a+') as reader:
                fcntl.flock(reader, fcntl.LOCK_SH | fcntl.LOCK_NB)
            with self.lock.open('a+') as writer, self.assertRaises(BlockingIOError):
                fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with patch.object(client, 'atomic_write', side_effect=export):
            metadata = client.recover_worker(self.root, self.job['id'], self.destination)
        self.assertEqual(written, ['42.png', '43.png', 'result.json'])
        self.assertEqual([row['seed'] for row in metadata['images']], [42, 43])
        self.assertEqual(prune(self.root, 3600, apply=True), [self.directory.name])
        self.assertTrue(self.lock.exists())
        self.assertFalse(self.directory.exists())
        self.assertTrue((self.destination / '43.png').exists())

    def test_corrupt_file_failure_releases_reader_lock(self):
        (self.directory / '43.png').write_bytes(b'corrupted original')
        with self.assertRaisesRegex(RuntimeError, 'checksum failed'):
            client.recover_worker(self.root, self.job['id'], self.destination)
        with self.lock.open('a+') as writer:
            fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.assertFalse((self.destination / 'result.json').exists())

    def test_standalone_cli_exports_without_importing_the_worker_package(self):
        child = subprocess.run([sys.executable, str(Path(client.__file__).resolve()),
                                '--recover-worker', self.job['id'], '--recovery-dir', str(self.root),
                                '--output-dir', str(self.destination)],
                               cwd=self.destination.parent, capture_output=True, text=True, timeout=10,
                               env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        self.assertEqual(child.returncode, 0, child.stderr)
        exported = self.destination / self.job['id']
        self.assertTrue((exported / 'result.json').exists())
        with Image.open(exported / '43.png') as image:
            self.assertEqual(image.getpixel((0, 0)), (43, 0, 0))

    def test_existing_lock_needs_only_read_access(self):
        self.lock.touch(mode=0o400)
        metadata = client.recover_worker(self.root, self.job['id'], self.destination)
        self.assertEqual([row['seed'] for row in metadata['images']], [42, 43])
        self.assertEqual(self.lock.stat().st_mode & 0o777, 0o400)

    def test_export_reads_unmerged_image_journals_without_mutating_manifest(self):
        manifest_path = self.directory / 'manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest['images'] = [entry for entry in manifest['images'] if entry['seed'] != 43]
        original_manifest_bytes = json.dumps(manifest).encode('utf-8')
        manifest_path.write_bytes(original_manifest_bytes)
        self.assertTrue((self.directory / '43.image.json').exists())

        metadata = client.recover_worker(self.root, self.job['id'], self.destination)
        self.assertEqual([row['seed'] for row in metadata['images']], [42, 43])
        with Image.open(self.destination / '43.png') as image:
            self.assertEqual(image.getpixel((0, 0)), (43, 0, 0))
        self.assertEqual(manifest_path.read_bytes(), original_manifest_bytes)


if __name__ == '__main__':
    unittest.main()
