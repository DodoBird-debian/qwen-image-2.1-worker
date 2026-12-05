"""Bounded CPU fitting of generated images, with exact final size checks."""
import base64
import itertools
import json
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from qwen_worker.images import encode_image
from qwen_worker.requests import GenerationRequest, InputError

logger = logging.getLogger(__name__)
MAX_INLINE_BYTES = 10_000_000
MIN_OUTPUT_SIDE = 256


def json_bytes(result):
    images = result.get('images')
    if not isinstance(images, list):
        return len(json.dumps(result, ensure_ascii=True).encode())
    return (len(json.dumps({**result, 'images': []}, ensure_ascii=True).encode())
            + sum(image_json_bytes(image) for image in images) + max(0, len(images)-1)*2)


def image_json_bytes(image):
    return len(json.dumps({**image, 'image_base64': ''}, ensure_ascii=True).encode()) + len(image['image_base64'])


@dataclass
class Candidate:
    metadata: dict
    path: Path | None
    size: int
    quality: int
    alpha_lost: bool
    changed: bool


def seed_outcomes(request, generated, returned, saved=(), failures=(), unavailable=()):
    outcomes = []
    for seed in request.resolved_seeds():
        if seed in returned:
            reason = 'returned'
        elif seed in unavailable:
            reason = 'recovery_unavailable'
        elif seed in failures:
            reason = 'encoding_failed'
        elif seed in generated:
            reason = 'size_limit'
        else:
            reason = 'not_generated'
        outcomes.append(dict(seed=str(seed), generated=seed in generated,
                             returned=seed in returned, recovery_saved=seed in saved,
                             reason=reason))
    return outcomes


def fit_output(result, originals, request, budget, *, final=True, generation_failed=False, stop_event=None):
    original_result = dict(result)
    seed_order = {seed: index for index, seed in enumerate(request.resolved_seeds())}
    by_seed = dict((seed, image) for image, seed in sorted(
        originals, key=lambda pair: seed_order.get(pair[1], len(seed_order))))
    existing = {image['seed']: image for image in result['images']}
    generated = set(by_seed)
    prior_delivery = result.get('delivery', {})
    prior_warnings = prior_delivery.get('warnings', [])
    saved = {int(row['seed']) for row in prior_delivery.get('seeds', []) if row.get('recovery_saved')}
    failures = {int(row['seed']) for row in prior_delivery.get('seeds', []) if row.get('reason') == 'encoding_failed'}
    unavailable = {int(row['seed']) for row in prior_delivery.get('seeds', []) if row.get('reason') == 'recovery_unavailable'}
    generated.update(int(row['seed']) for row in prior_delivery.get('seeds', []) if row.get('generated'))
    policy = getattr(request, 'delivery_policy', 'fit')

    def compose(images, selected):
        payload = {**original_result, 'images': images}
        warnings = [w for w in prior_warnings if not w.startswith('Returned ')]
        if any(c.metadata['mime_type'] == 'image/jpeg' for c in selected) and request.output_format != 'jpeg':
            warnings.append('JPEG fallback was used to fit the response size limit.')
        if any(c.alpha_lost for c in selected):
            warnings.append('JPEG does not support transparency; alpha was flattened on white.')
        if any((c.metadata['width'], c.metadata['height']) != by_seed[c.metadata['seed']].size for c in selected):
            warnings.append('Image dimensions were reduced to fit the response size limit.')
        if any(c.changed and c.quality < request.quality for c in selected):
            warnings.append('Encoding quality was reduced to fit the response size limit.')
        count = len(images)
        if unavailable:
            warnings.append(f'Returned {count} of {request.num_images} requested images from verified saved originals. Unavailable originals were not regenerated.')
        elif generation_failed:
            warnings.append(f'Returned {count} of {request.num_images} requested images after a generation pass failed. No inference was retried.')
        elif (final and count < request.num_images) or count < len(originals):
            warnings.append(f'Returned {count} of {request.num_images} requested images to fit the response size limit. Missing images were not retried.')
        payload['delivery'] = dict(prior_delivery, requested_images=request.num_images, returned_images=count,
                                   partial=count < request.num_images, warnings=list(dict.fromkeys(warnings)),
                                   seeds=seed_outcomes(request, generated, {c.metadata['seed'] for c in selected}, saved, failures, unavailable))
        return payload

    def candidate(entry, path, quality, changed):
        metadata = {k: v for k, v in entry.items() if k != 'image_base64'}
        source = by_seed[entry['seed']]
        alpha_lost = entry['mime_type'] == 'image/jpeg' and 'A' in source.getbands() and source.getchannel('A').getextrema()[0] < 255
        return Candidate(metadata, path, image_json_bytes(entry), quality, alpha_lost, changed)

    if stop_event is not None and stop_event.is_set():
        from qwen_worker.service import GenerationStopped
        raise GenerationStopped()
    # Existing encodings need no scratch files when the complete delivery
    # envelope fits. Include all warnings and per-seed metadata in this check.
    rows = [existing[seed] for seed in by_seed if seed in existing]
    if rows and len(rows) == len(by_seed):
        selected = compose(rows, [candidate(entry, None, request.quality, False) for entry in rows])
        size = json_bytes(selected)
        if size <= budget:
            result.clear()
            result.update(selected)
            return size

    if policy == 'strict':
        raise InputError(
            'Encoded images exceed the inline output limit under delivery_policy="strict".',
            code='SIZE_LIMIT_EXCEEDED',
            details={'budget_bytes': budget, 'delivery_policy': policy},
        )

    with tempfile.TemporaryDirectory(prefix='qwen-encoding-') as directory:
        pool = {seed: [] for seed in by_seed}
        attempts = dict.fromkeys(by_seed, 0)
        serial = 0

        def add(entry, quality, changed):
            nonlocal serial
            seed = entry['seed']
            if image_json_bytes(entry) > budget:
                return
            data = base64.b64decode(entry['image_base64'])
            serial += 1
            path = Path(directory) / str(serial)
            path.write_bytes(data)
            added = candidate(entry, path, quality, changed)
            if any(c.metadata == added.metadata and c.quality == quality and c.alpha_lost == added.alpha_lost and c.path.read_bytes() == data for c in pool[seed]):
                path.unlink()
                return
            pool[seed].append(added)
            if len(pool[seed]) > 16:
                # Keep requested encoding, smallest fallback, and largest useful resolutions.
                keep = sorted(pool[seed], key=lambda c: (c.changed, c.alpha_lost, -c.metadata['width']*c.metadata['height'], -c.quality))[:15]
                smallest = min(pool[seed], key=lambda c: c.size)
                if smallest not in keep:
                    keep.append(smallest)
                for old in pool[seed]:
                    if old not in keep:
                        old.path.unlink()
                pool[seed] = keep

        for seed, entry in existing.items():
            if seed in pool:
                add(entry, request.quality, False)

        def select(partial=False):
            choices = [items + ([None] if partial else []) for items in pool.values()]
            best = None
            best_rank = None
            for combination in itertools.product(*choices):
                if stop_event is not None and stop_event.is_set():
                    from qwen_worker.service import GenerationStopped
                    raise GenerationStopped()
                chosen = [c for c in combination if c is not None]
                if not chosen:
                    continue
                # Only tiny metadata is built during the search.
                rows = [{**c.metadata, 'image_base64': ''} for c in chosen]
                payload = compose(rows, chosen)
                size = json_bytes(payload) + sum(c.size-image_json_bytes(row) for c, row in zip(chosen, rows))
                if size > budget:
                    continue
                rank = (len(chosen), -sum(c.alpha_lost for c in chosen),
                        -sum(c.metadata['mime_type'] != 'image/'+request.output_format for c in chosen),
                        sum(c.metadata['width']*c.metadata['height'] for c in chosen),
                        sum(c.quality for c in chosen), tuple(c is not None for c in combination), -size)
                if best_rank is None or rank > best_rank:
                    best, best_rank = chosen, rank
            if best is None:
                return None
            rows = [{**c.metadata, 'image_base64': base64.b64encode(c.path.read_bytes()).decode('ascii')} for c in best]
            payload = compose(rows, best)
            if len(json.dumps(payload, ensure_ascii=True).encode()) > budget:
                raise InputError(
                    'Encoded response exceeded the inline output limit after final serialization.',
                    code='SIZE_LIMIT_EXCEEDED',
                    details={'budget_bytes': budget},
                )
            return payload

        # Original encodings get the first exact-budget check.
        selected = select()
        if selected is None:
            allow_lossy = policy != 'lossless_only'
            allow_resize = policy != 'no_resize'
            schedules = [(request.output_format, request.quality, 1.0, False)]
            if allow_lossy and request.output_format in ('jpeg', 'webp'):
                schedules += [(request.output_format, min(request.quality, q), 1.0, True) for q in (85, 70, 55, 40)]
            if allow_resize:
                for scale in (0.8, 0.5, 0.0):
                    q_val = min(request.quality, 40) if (allow_lossy and request.output_format != 'png') else request.quality
                    schedules.append((request.output_format, q_val, scale, allow_lossy and request.output_format != 'png'))
            fallback = 'webp' if request.transparent else 'jpeg'
            if allow_lossy:
                if fallback != request.output_format:
                    # Try full/half-resolution fallback before shrinking to 256px.
                    schedules += [(fallback, min(request.quality, q), 1.0, True) for q in (85, 70)]
                    if allow_resize:
                        schedules += [(fallback, min(request.quality, 85), 0.8, True),
                                      (fallback, min(request.quality, 70), 0.5, True)]
                if allow_resize:
                    schedules += [(fallback, min(request.quality, q), 0.0, True) for q in (85, 55, 25, 5, 1)]
                else:
                    schedules += [(fallback, min(request.quality, q), 1.0, True) for q in (55, 25, 5, 1)]
            tried = set()
            for fmt, quality, scale, lossy in schedules:
                if stop_event is not None and stop_event.is_set():
                    from qwen_worker.service import GenerationStopped
                    raise GenerationStopped()
                for seed, source in by_seed.items():
                    floor = min(1.0, MIN_OUTPUT_SIDE/min(source.size))
                    actual = max(floor, scale)
                    size = (max(1, int(source.width*actual)), max(1, int(source.height*actual)))
                    key = (seed, fmt, quality, size, lossy)
                    if key in tried or attempts[seed] >= 24:
                        continue
                    tried.add(key)
                    attempts[seed] += 1
                    resized = source if size == source.size else source.resize(size, Image.Resampling.LANCZOS)
                    try:
                        entry = encode_image(resized, fmt, quality, seed, optimize=True, lossy=lossy)
                        add(entry, quality, True)
                    except (OSError, ValueError, RuntimeError):
                        logger.exception('Optional encoding failed for seed %s', seed)
                    finally:
                        if resized is not source:
                            resized.close()
                selected = select()
                if selected is not None:
                    break
        if selected is None and policy != 'no_partial':
            selected = select(partial=True)
        if selected is None:
            raise InputError(
                'Encoded images exceed the inline output limit. No usable image fits; check saved originals by job ID.',
                code='SIZE_LIMIT_EXCEEDED',
                details={'budget_bytes': budget, 'delivery_policy': policy},
            )
        result.clear()
        result.update(selected)
        return json_bytes(result)
