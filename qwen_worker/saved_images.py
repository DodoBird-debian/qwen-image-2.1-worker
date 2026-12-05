"""Verify saved originals independently without authorizing replacement inference."""
import hashlib
import io
import logging
import re
import warnings
from PIL import Image
from qwen_worker.recovery import RecoveryError
from qwen_worker.requests import MAX_SEED

logger = logging.getLogger(__name__)


def declared_seeds(recovery, request):
    expected = {(request.seed + i) % (MAX_SEED + 1) for i in range(request.num_images)}
    seeds = {entry['seed'] for entry in recovery[1]['images']} if recovery else set()
    if not seeds <= expected:
        raise RecoveryError('Saved original seeds do not match the request. Inference was not retried.')
    return seeds


def read_originals(recovery, request, resources, *, stop_event=None):
    from qwen_worker.service import check_stop
    images, unavailable = [], {}
    if not recovery:
        return images, unavailable
    directory, manifest = recovery
    for entry in manifest['images']:
        check_stop(stop_event)
        seed = entry['seed']
        reason = 'metadata'
        try:
            if (entry.get('file') != f'{seed}.png' or entry.get('mime_type') != 'image/png' or
                    (entry.get('width'), entry.get('height')) != (request.width, request.height) or
                    not isinstance(entry.get('sha256'), str) or not re.fullmatch('[0-9a-f]{64}', entry['sha256'])):
                raise ValueError('Invalid original metadata')
            path = directory / entry['file']
            if path.is_symlink():
                raise ValueError('Unexpected original symlink')
            reason = 'read'
            size = path.stat().st_size
            reason = 'size'
            if size > request.width * request.height * 5 + 65536:
                raise ValueError('Original exceeds its pixel budget')
            reason = 'read'
            content = path.read_bytes()
            reason = 'checksum'
            if hashlib.sha256(content).hexdigest() != entry['sha256']:
                raise ValueError('Original checksum differs')
            reason = 'decode'
            with warnings.catch_warnings():
                warnings.simplefilter('error', Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(content)) as stored:
                    if stored.format != 'PNG' or stored.size != (request.width, request.height) or getattr(stored, 'n_frames', 1) != 1:
                        raise ValueError('Original encoding differs')
                    stored.verify()
                with Image.open(io.BytesIO(content)) as stored:
                    stored.load()
                    image = stored.copy()
            resources.callback(image.close)
            images.append((image, seed))
        except FileNotFoundError:
            unavailable[seed] = 'missing'
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning):
            unavailable[seed] = reason
        if seed in unavailable:
            logger.warning('Saved original seed %s is unavailable (%s); no inference replacement', seed, unavailable[seed])
    return images, unavailable
