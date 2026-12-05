"""Bounded CPU candidates for a rejected upload: originals plus retained inline bytes."""
import base64
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import io
import logging
import warnings

from PIL import Image
from qwen_worker.requests import GenerationRequest, MAX_SEED
from qwen_worker.transport import MAX_INLINE_BYTES

logger = logging.getLogger(__name__)


def _decode(content, size, formats):
    with warnings.catch_warnings():
        warnings.simplefilter('error', Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(content)) as image:
            if image.format not in formats or image.size != size or getattr(image, 'n_frames', 1) != 1:
                raise ValueError('Repacking image dimensions, format or frame count differ')
            image.load()
            return image.copy()


@contextmanager
def repack_candidates(job, recovery, output):
    directory, manifest = recovery
    identity = manifest.get('model')
    if identity and identity != {'id': output.get('model'), 'revision': output.get('revision')}:
        raise ValueError('Recovery model differs from delivery')
    request = GenerationRequest.parse(job['input'])
    seed = manifest['resolved_seed']
    if type(seed) is not int or not 0 <= seed <= MAX_SEED:
        raise ValueError('Invalid resolved recovery seed')
    if request.seeds is None:
        request = replace(request, seed=seed)
    dims = manifest.get('resolved_dimensions')
    if isinstance(dims, list) and len(dims) == 2 and all(type(x) is int for x in dims):
        request = replace(request, width=dims[0], height=dims[1])
    expected = set(request.resolved_seeds())
    frames, saved, originals = {}, set(), set()
    try:
        for entry in manifest['images']:
            seed = entry['seed']
            if type(seed) is not int or seed not in expected or seed in originals or entry['file'] != f'{seed}.png':
                raise ValueError('Unexpected recovery image identity')
            originals.add(seed)
            try:
                path = directory / entry['file']
                if path.stat().st_size > request.width * request.height * 5 + 65536:
                    raise ValueError('Recovery PNG exceeds pixel budget')
                content = path.read_bytes()
                if hashlib.sha256(content).hexdigest() != entry['sha256']:
                    raise ValueError('Recovery image checksum failed')
                frames[seed] = _decode(content, (request.width, request.height), {'PNG'})
                saved.add(seed)
            except (OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
                # A committed upload can still contain the only usable bytes.
                logger.warning('Original seed %s is unavailable; trying retained inline output', seed)
        entries, seen = [], set()
        mime_formats = {'image/png': 'PNG', 'image/jpeg': 'JPEG', 'image/webp': 'WEBP'}
        inline = output['images']
        if not isinstance(inline, list) or len(inline) > request.num_images:
            raise ValueError('Unexpected inline image count')
        for entry in inline:
            seed = entry['seed']
            if type(seed) is not int or seed not in expected or seed in seen:
                raise ValueError('Unexpected inline image identity')
            seen.add(seed)
            try:
                width, height = entry['width'], entry['height']
                encoded = entry['image_base64']
                if (type(width) is not int or type(height) is not int or not 1 <= width <= request.width
                        or not 1 <= height <= request.height or not isinstance(encoded, str)
                        or len(encoded) > MAX_INLINE_BYTES or entry['mime_type'] not in mime_formats):
                    raise ValueError('Inline image exceeds repacking limits')
                decoded = _decode(base64.b64decode(encoded, validate=True), (width, height),
                                  {mime_formats[entry['mime_type']]})
            except (OSError, ValueError, KeyError, Image.DecompressionBombError, Image.DecompressionBombWarning):
                if seed not in frames:
                    raise ValueError(f'No usable repacking pixels for inline seed {seed}')
                continue
            entries.append(entry)
            if seed in frames:
                decoded.close()  # Prefer lossless original pixels; retain this encoding as a fitter choice.
            else:
                frames[seed] = decoded
        if not frames:
            raise ValueError('No usable images available for repacking')
        output['images'] = entries
        # Inline fallback is usable, but it has not become a durable original.
        delivery = output.setdefault('delivery', {})
        delivery['seeds'] = [{**row, 'recovery_saved': int(row['seed']) in saved}
                             for row in delivery.get('seeds', [])]
        yield request, [(image, seed) for seed, image in frames.items()]
    finally:
        for image in frames.values():
            image.close()
