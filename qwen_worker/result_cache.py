"""Validated derived results; damaged cache files never authorize new inference."""
import base64
from dataclasses import dataclass
import hashlib
import io
import json
import os
import uuid

from PIL import Image

from qwen_worker.recovery import atomic_write
from qwen_worker.requests import MAX_SEED
from qwen_worker.transport import json_bytes

import logging
logger = logging.getLogger(__name__)
MAX_CACHE_BYTES = 10_064_000


@dataclass
class CachedResult:
    output: dict | None = None
    invalid: bool = False
    writable: bool = True


def save_result(recovery, result, *, enabled=True):
    if recovery is None or not enabled:
        return
    directory, manifest = recovery
    content = json.dumps(result).encode()
    atomic_write(directory / 'result.json', content)
    atomic_write(directory / 'result.meta.json', json.dumps({
        'version': 1, 'sha256': hashlib.sha256(content).hexdigest(),
        'request_sha256': manifest['request_sha256'], 'model': manifest.get('model'),
    }).encode())


def _validate(output, request, model, manifest, budget, stop_event):
    if not isinstance(output, dict) or output.get('model') != model['id'] or output.get('revision') != model['revision']:
        raise ValueError('Cached model identity differs')
    images = output.get('images')
    if not isinstance(images, list) or not 1 <= len(images) <= request.num_images:
        raise ValueError('Cached image count is invalid')
    if json_bytes(output) > budget:
        raise ValueError('Cached response exceeds the current output budget')
    expected = [(request.seed + i) % (MAX_SEED + 1) for i in range(request.num_images)]
    returned = set()
    formats = {'image/png': 'PNG', 'image/jpeg': 'JPEG', 'image/webp': 'WEBP'}
    for entry in images:
        from qwen_worker.service import check_stop
        check_stop(stop_event)
        if not isinstance(entry, dict):
            raise ValueError('Cached image metadata is invalid')
        seed, width, height = entry.get('seed'), entry.get('width'), entry.get('height')
        if (type(seed) is not int or seed not in expected or seed in returned or
                type(width) is not int or type(height) is not int or
                not 1 <= width <= request.width or not 1 <= height <= request.height):
            raise ValueError('Cached image identity or dimensions are invalid')
        returned.add(seed)
        mime = entry.get('mime_type')
        if mime not in formats or (request.transparent and mime == 'image/jpeg'):
            raise ValueError('Cached image format is invalid')
        raw = base64.b64decode(entry['image_base64'], validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            if image.format != formats[mime] or image.size != (width, height) or getattr(image, 'n_frames', 1) != 1:
                raise ValueError('Cached image encoding differs from its metadata')
            image.verify()
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
    delivery = output.get('delivery')
    if (not isinstance(delivery, dict) or delivery.get('requested_images') != request.num_images or
            type(delivery.get('requested_images')) is not int or type(delivery.get('returned_images')) is not int or
            delivery.get('returned_images') != len(images) or delivery.get('partial') is not (len(images) < request.num_images) or
            not isinstance(delivery.get('warnings'), list) or any(not isinstance(w, str) for w in delivery['warnings'])):
        raise ValueError('Cached delivery metadata is invalid')
    rows = delivery.get('seeds')
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError('Cached seed outcomes are invalid')
    saved = {entry['seed'] for entry in manifest['images']}
    for seed, row in zip(expected, rows):
        if (not isinstance(row, dict) or row.get('seed') != str(seed) or
                any(type(row.get(flag)) is not bool for flag in ('generated', 'returned', 'recovery_saved')) or
                row['returned'] != (seed in returned) or
                (row['returned'] and (not row['generated'] or row.get('reason') != 'returned')) or
                (row['recovery_saved'] and seed not in saved) or
                row.get('reason') not in ('returned', 'encoding_failed', 'size_limit', 'not_generated', 'recovery_unavailable') or
                (row.get('reason') == 'recovery_unavailable' and row['recovery_saved']) or
                (not row['returned'] and row.get('reason') == 'returned') or
                (row['generated'] == (row.get('reason') == 'not_generated'))):
            raise ValueError('Cached seed outcomes disagree with images')


def load_result(recovery, request, model, budget, *, stop_event=None):
    if recovery is None:
        return CachedResult()
    directory, manifest = recovery
    path, metadata = directory / 'result.json', directory / 'result.meta.json'
    try:
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            # A prior damaged cache must not turn a later restart into a fresh
            # generation merely because quarantine removed the active filename.
            invalid = metadata.exists() or next(directory.glob('result.invalid-*.json'), None) is not None
            return CachedResult(invalid=invalid)
        if size > min(MAX_CACHE_BYTES, budget):
            raise ValueError('Cached file exceeds the current output budget')
        content = path.read_bytes()
        if metadata.exists():
            if metadata.stat().st_size > 4096:
                raise ValueError('Cached identity metadata is too large')
            identity = json.loads(metadata.read_bytes())
            if (identity.get('version') != 1 or identity.get('request_sha256') != manifest['request_sha256'] or
                    identity.get('model') != model or identity.get('sha256') != hashlib.sha256(content).hexdigest()):
                raise ValueError('Cached identity or checksum is invalid')
        output = json.loads(content)
        _validate(output, request, model, manifest, budget, stop_event)
        from qwen_worker.service import check_stop
        check_stop(stop_event)
        return CachedResult(output=output)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, SyntaxError, Image.DecompressionBombError) as error:
        logger.warning('Ignoring invalid derived result cache for job %s: %s', manifest['job_id'], error)
        try:
            suffix = uuid.uuid4().hex
            path.rename(directory / f'result.invalid-{suffix}.json')
            if metadata.exists():
                metadata.rename(directory / f'result.invalid-{suffix}.meta.json')
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            return CachedResult(invalid=True)
        except OSError:
            # Retain the suspect bytes if quarantine is unavailable. CPU delivery
            # can still proceed, but must not overwrite that diagnostic evidence.
            logger.warning('Could not quarantine the derived cache; retaining it without further cache writes')
            return CachedResult(invalid=True, writable=False)
