"""Durable, immutable final envelopes; these files never contain queue credentials."""
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import tempfile

from qwen_worker.recovery import atomic_write, open_job

logger = logging.getLogger(__name__)

DEFAULT_ROOT = Path('/runpod-volume/qwen-recovery')
FALLBACK_ROOT = Path('/tmp/qwen-recovery')
MAX_BODY_BYTES = 10_064_000


def prepare_delivery_storage():
    """Prepare durable recovery storage before model loading/queue registration.

    Uses QWEN_RECOVERY_DIR when explicitly configured, /runpod-volume/qwen-recovery
    when a RunPod Network Volume is mounted, or falls back to /tmp/qwen-recovery on
    ephemeral/cached-model endpoints without a Network Volume.
    """
    configured = os.environ.get('QWEN_RECOVERY_DIR')
    if configured:
        root = Path(configured)
    elif DEFAULT_ROOT.parent.is_mount():
        root = DEFAULT_ROOT
    else:
        root = FALLBACK_ROOT
        logger.warning(
            "[RECOVERY] QWEN_RECOVERY_DIR is unset and %s is not mounted; "
            "falling back to local ephemeral storage: %s",
            DEFAULT_ROOT.parent,
            root,
        )
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, probe = tempfile.mkstemp(prefix='.delivery-probe-', dir=root)
    os.close(fd)
    try:
        atomic_write(Path(probe), b'outbox-ready')
    finally:
        Path(probe).unlink(missing_ok=True)
    os.environ['QWEN_RECOVERY_DIR'] = str(root)
    return root


def load_delivery(job, recovery=None):
    if recovery is None:
        recovery = open_job(job)
    if recovery is None:
        return None
    directory, manifest = recovery
    state = directory / 'delivery.json'
    if not state.exists():
        return None
    record = json.loads(state.read_text())
    if record.get('job_id') != job['id'] or record.get('request_sha256', manifest['request_sha256']) != manifest['request_sha256']:
        raise ValueError('Delivery request identity mismatch')
    name = record.get('body_file', 'delivery-body.json')
    if name != 'delivery-body.json' and not re.fullmatch(r'delivery-[0-9a-f]{64}\.json', name):
        raise ValueError('Unexpected delivery filename')
    path = directory / name
    if path.stat().st_size > MAX_BODY_BYTES:
        raise ValueError('Delivery payload exceeds the wire limit')
    body = path.read_text()
    if hashlib.sha256(body.encode()).hexdigest() != record['sha256']:
        raise ValueError('Delivery payload checksum failed')
    envelope = json.loads(body)
    output = envelope.get('output')
    if not isinstance(output, dict) or not isinstance(output.get('images'), list) or not output['images']:
        raise ValueError('Delivery payload contains no images')
    identity = manifest.get('model')
    if identity and identity != {'id': output.get('model'), 'revision': output.get('revision')}:
        raise ValueError('Recovery model differs from delivery')
    return record, body, envelope


def save_delivery(job, body, *, repacked=False):
    recovery = open_job(job)
    if recovery is None:
        raise RuntimeError('Durable delivery storage is not configured')
    directory, manifest = recovery
    content = body.encode()
    if len(content) > MAX_BODY_BYTES:
        raise ValueError('Delivery payload exceeds the wire limit')
    digest = hashlib.sha256(content).hexdigest()
    name = 'delivery-' + digest + '.json'
    # Content-addressing keeps the previous commit valid if replacement crashes
    # between writing its bytes and advancing the atomic state record.
    atomic_write(directory / name, content)
    record = dict(job_id=job['id'], request_sha256=manifest['request_sha256'],
                  body_file=name, sha256=digest, wire_bytes=len(content),
                  status='ready', repacked=repacked)
    atomic_write(directory / 'delivery.json', json.dumps(record).encode())
    return record


def delivery_status(directory, status, http_status=None):
    state = directory / 'delivery.json'
    record = json.loads(state.read_text())
    record.update(status=status, http_status=http_status)
    atomic_write(state, json.dumps(record).encode())


def delivery_output(job, recovery):
    saved = load_delivery(job, recovery)
    if saved is None:
        return None
    _, _, envelope = saved
    # A previous process's stop request is part of the immutable wire envelope,
    # not evidence about this process's GPU health. The adapter replays it as-is.
    return envelope['output']
