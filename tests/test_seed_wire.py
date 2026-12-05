"""Exact UI-produced wire bodies must survive Python JSON and worker request parsing."""
import json
from pathlib import Path
import unittest
from qwen_worker.requests import GenerationRequest, MAX_SEED


class SeedWireTests(unittest.TestCase):
    def test_all_six_real_ui_bodies_preserve_exact_integer_and_wrapped_output_identity(self):
        fixture = Path(__file__).parent / 'fixtures/seed-wire.json'
        for entry in json.loads(fixture.read_text())['cases']:
            with self.subTest(case=entry['name']):
                data = json.loads(entry['body'])['input']
                self.assertIs(type(data['seed']), int)
                request = GenerationRequest.parse(data)
                self.assertEqual(request.seed, int(entry['expectedSeeds'][0]))
                self.assertEqual([(request.seed + i) % (MAX_SEED + 1) for i in range(request.num_images)],
                                 list(map(int, entry['expectedSeeds'])))

    def test_fixture_matches_the_paired_ui_checkout_when_present(self):
        paired = Path(__file__).resolve().parents[2] / 'qwen-web-ui/tests/fixtures/seed-wire.json'
        if not paired.is_file():
            self.skipTest('Paired UI checkout is optional; local parser fixtures still run.')
        self.assertEqual((Path(__file__).parent / 'fixtures/seed-wire.json').read_bytes(), paired.read_bytes())
