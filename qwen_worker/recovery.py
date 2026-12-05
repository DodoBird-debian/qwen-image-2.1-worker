"""Saved originals and replay metadata on a private shared filesystem."""
import argparse
import fcntl
import hashlib
import io
import json
import logging
import math
import os
import re
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from PIL import Image
from qwen_worker.requests import InputError, MAX_SEED

logger = logging.getLogger(__name__)


class RecoveryError(InputError):
    """Stored output needs operator repair, not new inference or GPU replacement."""

    def __init__(self, message: str, *, code: str = "RECOVERY_CORRUPT", details=None, retryable: bool = False):
        super().__init__(message, code=code, details=details, retryable=retryable)


@contextmanager
def job_lock(job, *, stop_event=None):
    from qwen_worker.service import check_stop
    check_stop(stop_event)
    root = os.environ.get("QWEN_RECOVERY_DIR")
    if not root or not isinstance(job, dict) or not isinstance(job.get("id"), str):
        yield
        return
    directory = Path(root)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    key = hashlib.sha256(job["id"].encode()).hexdigest()
    with (directory / (key + ".lock")).open("a+") as lock:
        acquired = False
        try:
            if stop_event is None:
                fcntl.flock(lock, fcntl.LOCK_EX)
                acquired = True
            else:
                while not acquired:
                    check_stop(stop_event)
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        acquired = True
                    except BlockingIOError:
                        stop_event.wait(0.05)
                check_stop(stop_event)
            yield
        finally:
            if acquired:
                fcntl.flock(lock, fcntl.LOCK_UN)


def open_job(job):
    root = os.environ.get("QWEN_RECOVERY_DIR")
    if not root or not isinstance(job, dict) or not isinstance(job.get("id"), str):
        return None
    key = hashlib.sha256(job["id"].encode()).hexdigest()
    fingerprint = hashlib.sha256(json.dumps(job.get("input", {}), sort_keys=True,
                                            separators=(",", ":")).encode()).hexdigest()
    directory = Path(root) / key
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("request_sha256") != fingerprint or manifest.get('job_id') != job['id']:
            raise RecoveryError("Recovery job ID was reused for a different input")
    else:
        manifest = {"job_id": job["id"], "request_sha256": fingerprint, "images": []}
        atomic_write(manifest_path, json.dumps(manifest).encode())
    entries = manifest.get('images')
    if (not isinstance(entries, list) or len(entries) > 4 or
            any(not isinstance(entry, dict) or type(entry.get('seed')) is not int or
                not 0 <= entry['seed'] <= MAX_SEED for entry in entries) or
            len({entry['seed'] for entry in entries}) != len(entries) or
            ('resolved_seed' in manifest and (type(manifest['resolved_seed']) is not int or
                                             not 0 <= manifest['resolved_seed'] <= MAX_SEED))):
        raise RecoveryError('Recovery manifest identity is invalid. Inference was not retried.')
    return directory, _adopt_image_journals(directory, manifest, job)


def _adopt_image_journals(directory, manifest, job):
    """Recover a committed image whose later aggregate-manifest write failed."""
    if 'resolved_seed' not in manifest or 'model' not in manifest:
        return manifest
    known = {entry['seed'] for entry in manifest['images']}
    journals = [path for path in directory.glob('*.image.json')
                if path.name.split('.')[0] not in {str(seed) for seed in known}]
    if not journals:
        return manifest
    from dataclasses import replace
    from qwen_worker.requests import GenerationRequest
    request = GenerationRequest.parse(job.get('input', {}))
    if request.seeds is None:
        request = replace(request, seed=manifest['resolved_seed'])
    dims = manifest.get('resolved_dimensions')
    if isinstance(dims, list) and len(dims) == 2 and all(type(x) is int for x in dims):
        request = replace(request, width=dims[0], height=dims[1])
    seeds = set(request.resolved_seeds())
    adopted = []
    for path in journals:
        try:
            journal = json.loads(path.read_text())
            entry = journal['image']
            seed = entry['seed']
            if (type(seed) is not int or seed not in seeds or path.name != f'{seed}.image.json' or
                    journal['request_sha256'] != manifest['request_sha256'] or journal['model'] != manifest['model'] or
                    entry['file'] != f'{seed}.png' or entry['mime_type'] != 'image/png' or
                    (entry['width'], entry['height']) != (request.width, request.height)):
                raise ValueError('Image journal identity mismatch')
            pixels = directory / entry['file']
            if pixels.stat().st_size > request.width * request.height * 5 + 65536:
                raise ValueError('Recovery PNG exceeds its pixel budget')
            content = pixels.read_bytes()
            if hashlib.sha256(content).hexdigest() != entry['sha256']:
                raise ValueError('Image journal checksum failed')
            with Image.open(io.BytesIO(content)) as image:
                if image.format != 'PNG' or image.size != (request.width, request.height):
                    raise ValueError('Image journal dimensions differ')
                image.load()
            adopted.append(entry)
        except (OSError, ValueError, KeyError, TypeError):
            logger.warning('Ignoring invalid recovery image journal %s', path.name)
    if not adopted:
        return manifest
    committed = {**manifest, 'images': [*manifest['images'], *adopted]}
    atomic_write(directory / 'manifest.json', json.dumps(committed).encode())
    return committed


def atomic_write(path, data):
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def save_image(recovery, image, seed):
    if recovery is None:
        return
    directory, manifest = recovery
    output = io.BytesIO()
    image.save(output, format="PNG")
    data = output.getvalue()
    name = f"{seed}.png"
    atomic_write(directory / name, data)
    entry = {"seed": seed, "file": name, "width": image.width,
                               "height": image.height, "mime_type": "image/png",
                               "sha256": hashlib.sha256(data).hexdigest()}
    atomic_write(directory / f'{seed}.image.json', json.dumps({
        'request_sha256': manifest['request_sha256'], 'model': manifest.get('model'), 'image': entry,
    }).encode())
    next_manifest = {**manifest, 'images': [item for item in manifest['images'] if item['seed'] != seed] + [entry]}
    atomic_write(directory / "manifest.json", json.dumps(next_manifest).encode())
    # Publish only after the manifest's rename and directory fsync both succeed.
    manifest.clear()
    manifest.update(next_manifest)


def prune(root, older_than_seconds, *, apply=False):
    """List or remove old job directories while holding their persistent locks."""
    if not math.isfinite(older_than_seconds) or older_than_seconds <= 0:
        raise ValueError("Retention period must be finite and positive")
    root = Path(root)
    now = time.time()
    selected = []
    for directory in root.iterdir():
        if not re.fullmatch(r"[0-9a-f]{64}", directory.name) or directory.is_symlink() or not directory.is_dir():
            continue
        with (root / (directory.name + ".lock")).open("a+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            try:
                modified = max([directory.stat().st_mtime] +
                               [item.stat().st_mtime for item in directory.iterdir() if not item.is_symlink()])
                if now - modified < older_than_seconds:
                    continue
                selected.append(directory.name)
                if apply:
                    shutil.rmtree(directory)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
    if apply:
        for lock_path in root.iterdir():
            if not re.fullmatch(r"[0-9a-f]{64}\.lock", lock_path.name) or lock_path.is_symlink() or not lock_path.is_file():
                continue
            if (root / lock_path.name[:-5]).exists():
                continue
            try:
                if now - lock_path.stat().st_mtime < older_than_seconds:
                    continue
                with lock_path.open("a+") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    try:
                        if not (root / lock_path.name[:-5]).exists():
                            lock_path.unlink(missing_ok=True)
                    finally:
                        fcntl.flock(lock, fcntl.LOCK_UN)
            except OSError:
                continue
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prune old worker recovery data")
    parser.add_argument("--root", default=os.environ.get("QWEN_RECOVERY_DIR"), required=not os.environ.get("QWEN_RECOVERY_DIR"))
    parser.add_argument("--older-than-hours", type=float, required=True)
    parser.add_argument("--apply", action="store_true", help="Delete listed directories. The default is a dry run.")
    args = parser.parse_args()
    for key in prune(args.root, args.older_than_hours * 3600, apply=args.apply):
        print(key)
