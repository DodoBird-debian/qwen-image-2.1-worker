"""Retain paid response bytes independently of local codec support or exports."""
import base64
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image
from scripts import client


class ReceivedResponseTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.args = SimpleNamespace(endpoint_id='fixture', output_dir=self.root, timeout=10,
                                    resume=None, discard_uncertain=False)
        self.receipt = self.root / '.runpod/fixture.json'
        self.images = []
        for seed, fmt in ((42, 'PNG'), (43, 'WEBP')):
            stream = io.BytesIO(); Image.new('RGBA', (32, 32), (seed, 0, 0, 127)).save(stream, format=fmt)
            self.images.append({'seed': seed, 'mime_type': f'image/{fmt.lower()}', 'width': 32, 'height': 32,
                                'image_base64': base64.b64encode(stream.getvalue()).decode()})
        self.result = {'id': 'accepted', 'status': 'COMPLETED', 'output': {'images': self.images}}
        self.destination = self.root / 'accepted'

    def submit(self):
        return patch.object(client, 'api_call', side_effect=[{'id': 'accepted', 'status': 'IN_QUEUE'}, self.result])

    def unsupported_webp(self, stream, *args, **kwargs):
        if stream.getvalue() == base64.b64decode(self.images[1]['image_base64']):
            raise OSError('Fixture local WebP codec unavailable')
        return self.native_open(stream, *args, **kwargs)

    def test_mixed_codec_failure_retains_exact_bytes_identity_and_safe_metadata(self):
        secret = 'fixture-private-key-never-journalled'; self.native_open = Image.open
        self.result['authorization'] = secret
        self.result['input'] = {'images': ['private-request-image-echo']}
        self.result['output']['request_echo'] = {'api_key': secret}
        self.result['output']['parameters'] = {'num_inference_steps': 8, 'api_key': secret}
        self.images[1]['authorization'] = secret
        with self.submit() as api, patch.object(client.Image, 'open', side_effect=self.unsupported_webp), patch('builtins.print'):
            metadata = client.collect_job(self.args, secret, {'input': {'prompt': 'private request'}})
        self.assertEqual(api.call_count, 2)
        self.assertEqual([entry['seed'] for entry in metadata['images']], [42])
        self.assertEqual(metadata['unvalidated_images'][0]['seed'], 43)
        self.assertEqual(metadata['unvalidated_images'][0]['state'], 'decode_failed')
        self.assertTrue((self.destination / 'received.json').is_file(), 'Returned bytes must survive in a committed local capture')
        captured = client.read_received(self.destination / 'received.json')
        self.assertEqual(captured['output']['images'][1]['image_base64'], self.images[1]['image_base64'])
        self.assertEqual((captured['id'], captured['client_endpoint']), ('accepted', 'fixture'))
        for path in self.root.rglob('*'):
            if path.is_file():
                self.assertNotIn(secret.encode(), path.read_bytes())
                self.assertNotIn(b'private-request-image-echo', path.read_bytes())
        self.assertFalse(self.receipt.exists()) # Every returned image is durably captured.

    def test_all_decodes_fail_then_resume_locally_even_when_remote_is_expired(self):
        with self.submit(), patch.object(client.Image, 'open', side_effect=OSError('Fixture decoder outage')), patch('builtins.print'):
            with self.assertRaisesRegex(RuntimeError, 'no usable generated images'):
                client.collect_job(self.args, 'fixture-key', {'input': {}})
        self.assertEqual(json.loads(self.receipt.read_text())['id'], 'accepted')
        failed = json.loads((self.destination / 'result.json').read_text())
        self.assertEqual(len(failed['unvalidated_images']), 2)
        self.args.resume = 'accepted'
        with patch.object(client, 'api_call', side_effect=client.RunpodHTTPError(404)) as api:
            recovered = client.collect_job(self.args, '', None)
        api.assert_not_called()
        self.assertEqual([entry['seed'] for entry in recovered['images']], [42, 43])
        self.assertEqual(recovered['unvalidated_images'], [])
        self.assertFalse(self.receipt.exists())

    def test_new_cli_process_can_decode_or_resume_capture_without_credentials_or_network(self):
        self.native_open = Image.open
        with self.submit(), patch.object(client.Image, 'open', side_effect=self.unsupported_webp), patch('builtins.print'):
            client.collect_job(self.args, 'fixture-key', {'input': {}})
        env = {key: value for key, value in os.environ.items() if key != 'RUNPOD_API_KEY'}
        program = "from scripts import client\ndef forbidden(*a, **k): raise AssertionError('Unexpected network request')\nclient.api_call=forbidden\nclient.main()"
        commands = [
            ['--decode', str(self.destination / 'received.json'), '--output-dir', str(self.root / 'decoded')],
            ['fixture', '--resume', 'accepted', '--output-dir', str(self.root)],
        ]
        for args in commands:
            process = subprocess.run([sys.executable, '-c', program, *args], env=env, capture_output=True,
                                     text=True, timeout=10)
            self.assertEqual(process.returncode, 0, process.stderr)
            metadata = json.loads(process.stdout)
            self.assertEqual([entry['seed'] for entry in metadata['images']], [42, 43])
            self.assertNotIn('image_base64', process.stdout)

    def test_failed_journal_commit_keeps_receipt_and_never_starts_decoder(self):
        for stage in ('body', 'manifest'):
            with self.subTest(stage=stage):
                # Separate job directories/receipts for each injected disk failure.
                root = self.root / stage; root.mkdir(); self.args.output_dir = root; self.args.resume = None
                native_write = client.atomic_write

                def write(path, value):
                    if (stage == 'body' and path.name.startswith('received-')) or (stage == 'manifest' and path.name == 'received.json'):
                        raise OSError('Fixture journal disk failure')
                    return native_write(path, value)

                decoder = Mock(side_effect=AssertionError('Decoder ran before durable capture'))
                with self.submit(), patch.object(client, 'atomic_write', side_effect=write), \
                     patch.object(client.Image, 'open', decoder), patch('builtins.print'):
                    with self.assertRaises(OSError):
                        client.collect_job(self.args, 'fixture-key', {'input': {}})
                decoder.assert_not_called()
                self.assertEqual(json.loads((root / '.runpod/fixture.json').read_text())['id'], 'accepted')
                if stage == 'manifest':
                    self.args.resume = 'accepted'
                    with patch.object(client, 'api_call', side_effect=AssertionError('Ignored committed orphan capture')):
                        metadata = client.collect_job(self.args, '', None)
                    self.assertEqual(len(metadata['images']), 2)

    def test_export_write_failure_retries_from_capture_without_refetching(self):
        native_write = client.atomic_write

        def write(path, value):
            if path.name == 'image-1.webp': raise OSError('Fixture export disk failure')
            return native_write(path, value)

        with self.submit(), patch.object(client, 'atomic_write', side_effect=write), patch('builtins.print'):
            with self.assertRaises(OSError): client.collect_job(self.args, 'fixture-key', {'input': {}})
        self.assertTrue(self.receipt.exists())
        self.args.resume = 'accepted'
        with patch.object(client, 'api_call', side_effect=AssertionError('Refetched captured response')):
            metadata = client.collect_job(self.args, '', None)
        self.assertEqual(len(metadata['images']), 2)

    def test_bounded_capture_rejects_excess_size_or_count_before_decoder_and_keeps_receipt(self):
        for fault in ('size', 'count'):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as root:
                self.args.output_dir = Path(root); self.args.resume = None
                result = json.loads(json.dumps(self.result))
                if fault == 'count': result['output']['images'] *= 3
                decoder = Mock(side_effect=AssertionError('Decoded a response before bounded capture'))
                with patch.object(client, 'api_call', side_effect=[{'id': 'accepted', 'status': 'IN_QUEUE'}, result]), \
                     patch.object(client, 'MAX_RECEIVED_BYTES', 128 if fault == 'size' else 10_064_000), \
                     patch.object(client.Image, 'open', decoder), patch('builtins.print'):
                    with self.assertRaisesRegex(RuntimeError, 'limit|count'):
                        client.collect_job(self.args, 'fixture-key', {'input': {}})
                decoder.assert_not_called()
                self.assertEqual(json.loads((Path(root) / '.runpod/fixture.json').read_text())['id'], 'accepted')

    def test_corrupt_or_foreign_capture_retains_receipt_and_never_uses_remote_fallback(self):
        for fault in ('checksum', 'endpoint', 'job'):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as root:
                self.args.output_dir = Path(root); self.args.resume = None
                with self.submit(), patch.object(client.Image, 'open', side_effect=OSError('Fixture decoder unavailable')), patch('builtins.print'):
                    with self.assertRaises(RuntimeError): client.collect_job(self.args, 'fixture-key', {'input': {}})
                directory = Path(root) / 'accepted'; pointer = directory / 'received.json'
                manifest = json.loads(pointer.read_text())
                if fault == 'checksum': (directory / manifest['file']).write_text('damaged')
                else:
                    captured = client.read_received(pointer)
                    captured['client_endpoint' if fault == 'endpoint' else 'id'] = 'foreign'
                    client.journal_received(captured, directory)
                self.args.resume = 'accepted'
                with patch.object(client, 'api_call', side_effect=AssertionError('Used remote fallback')):
                    with self.assertRaises(RuntimeError): client.collect_job(self.args, '', None)
                self.assertTrue((Path(root) / '.runpod/fixture.json').exists())
