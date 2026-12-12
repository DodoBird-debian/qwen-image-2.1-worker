"""Request orchestration, independent of GPU loading so it can be tested on CPU."""

import hashlib
import logging
import threading
import time
import traceback
from dataclasses import replace
from collections.abc import Callable
from contextlib import ExitStack, contextmanager, nullcontext

from qwen_worker.config import Settings
from qwen_worker.images import decode_images, encode_image
from qwen_worker.memory import GIB, MemoryEstimate, estimate, text_token_bound
from qwen_worker.requests import MAX_SEED, GenerationRequest, InputError, auto_dimensions_from_reference
from qwen_worker.transport import MAX_INLINE_BYTES, fit_output, json_bytes, seed_outcomes
from qwen_worker.recovery import RecoveryError, open_job, save_image, atomic_write
from qwen_worker.saved_images import declared_seeds, read_originals
from qwen_worker.result_cache import load_result, save_result
from qwen_worker.outbox import delivery_output
import json

logger = logging.getLogger("qwen_worker.service")
OUTPUT_ENVELOPE_HEADROOM = 4096


def _commit_metadata(directory, manifest):
    try:
        atomic_write(directory / 'manifest.json', json.dumps(manifest).encode())
    except OSError as error:
        raise RecoveryError('Recovery metadata could not be committed. Inference was not retried.') from error


class GenerationStopped(Exception):
    """The queue cancelled the job at a safe checkpoint."""


def check_stop(stop_event: threading.Event | None) -> None:
    if stop_event is not None and stop_event.is_set():
        raise GenerationStopped()


def _is_cuda_oom(error: Exception) -> bool:
    name = type(error).__name__
    message = str(error).lower()
    return "outofmemory" in name.lower() or "out of memory" in message


def _clear_cuda_cache() -> None:
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


class ImageService:
    def __init__(
        self, pipeline, generator_factory: Callable, settings: Settings,
        memory_budget: Callable[[], int] | None = None,
        release_memory: Callable[[], None] | None = None,
        phase_budgets: Callable[[], dict[str, int]] | None = None,
        job_context: Callable | None = None,
        preflight: Callable | None = None,
        sampling_steps: int | None = None,
    ):
        self.pipeline = pipeline
        self.generator_factory = generator_factory
        self.settings = settings
        self.memory_budget = memory_budget
        self.release_memory = release_memory
        self.phase_budgets = phase_budgets
        self.job_context = job_context
        self.preflight = preflight
        self.sampling_steps = sampling_steps
        self._lock = threading.Lock()

    def check_memory(self, request: GenerationRequest, references: list) -> tuple[MemoryEstimate, bool]:
        need = estimate(
            [image.size for image in references], request.output_resolution,
            request.width, request.height, len(request.effective_prompt),
            request.true_cfg_scale > 1, request.use_kv_cache, request.num_images,
            positive_text_tokens=text_token_bound(request.effective_prompt, len(references)),
            negative_text_tokens=text_token_bound(request.negative_prompt or "", len(references)),
        )
        if self.phase_budgets is not None:
            budgets = self.phase_budgets()
        elif self.memory_budget is not None:
            budget = self.memory_budget()
            budgets = dict.fromkeys(("conditioning", "denoising", "decoding"), budget)
        else:
            logger.info("Memory guard disabled; estimates remain advisory")
            return need, request.num_images > 1

        sequential = {"conditioning": need.conditioning_bytes,
                      "denoising": need.total_bytes, "decoding": need.decoding_bytes}
        parallel = {"conditioning": need.conditioning_bytes,
                    "denoising": need.parallel_total_bytes, "decoding": need.parallel_decoding_bytes}
        for phase, required in sequential.items():
            available = budgets[phase]
            logger.info("Memory estimate %s: sequential %.2f GiB, batch %.2f GiB, tensor budget %.2f GiB",
                        phase, required / GIB, parallel[phase] / GIB, available / GIB)
            if required > available:
                raise InputError(
                    f"Request needs an estimated {required / GIB:.1f} GiB for {phase} tensors "
                    f"but only {available / GIB:.1f} GiB is available after model placement. "
                    "Use fewer references, smaller dimensions/output_resolution, a shorter prompt, "
                    "or a GPU/offload configuration with more headroom.",
                    code="VRAM_EXCEEDED",
                    details={"phase": phase, "required_bytes": required, "available_bytes": available},
                )
        can_parallel = request.num_images > 1 and all(
            required <= budgets[phase] for phase, required in parallel.items()
        )
        logger.info("Routing %d output(s): %s; prefix KV %.2f GiB/sample, %.2f GiB/batch (heuristic admission)",
                    request.num_images, "parallel" if can_parallel else "sequential",
                    need.kv_cache_bytes / GIB, need.parallel_kv_cache_bytes / GIB)
        return need, can_parallel

    def _check_output_size(self, result: dict) -> int:
        # Restore the documented original cap with headroom for Runpod's envelope
        # and the final timing field. Measure JSON bytes, not container size.
        size = json_bytes(result)
        if size > min(self.settings.max_output_bytes, MAX_INLINE_BYTES) - OUTPUT_ENVELOPE_HEADROOM:
            raise InputError(
                "Encoded images exceed the inline output limit. Use fewer images, "
                "smaller dimensions, or JPEG when transparency is not required.",
                code="SIZE_LIMIT_EXCEEDED",
            )
        return size

    def _fit_output(self, result: dict, originals: list, request: GenerationRequest,
                    *, final: bool = True, generation_failed: bool = False, stop_event=None) -> int:
        budget = min(self.settings.max_output_bytes, MAX_INLINE_BYTES) - OUTPUT_ENVELOPE_HEADROOM
        return fit_output(result, originals, request, budget, final=final, generation_failed=generation_failed, stop_event=stop_event)

    def _encode_pixels(self, encoded: list, image, seed: int, request: GenerationRequest) -> bool:
        try:
            encoded.append(encode_image(image, request.output_format, request.quality, seed))
            return True
        except Exception:
            logger.exception("Encoding failed for seed %s; retaining original pixels for CPU fitting", seed)
            return False

    def _append_images(self, encoded: list, output, seeds: list[int],
                       request: GenerationRequest, originals: list, recovery=None,
                       recovery_errors: list | None = None) -> list[int]:
        images = getattr(output, "images", None)
        if images is None or len(images) != len(seeds):
            actual = None if images is None else len(images)
            raise RuntimeError(f"Pipeline returned {actual} images; expected {len(seeds)}")
        started = time.perf_counter()
        failed = []
        for image, seed in zip(images, seeds):
            originals.append((image, seed))
            try:
                save_image(recovery, image, seed)
            except Exception:
                logger.exception("Recovery storage failed for seed %s", seed)
                if recovery_errors is not None:
                    recovery_errors.append(seed)
            if not self._encode_pixels(encoded, image, seed, request):
                failed.append(seed)
        logger.info("Output encoding: %d image(s), %.3fs", len(seeds), time.perf_counter() - started)
        return failed

    def handle(self, job: dict, *, stop_event: threading.Event | None = None) -> dict:
        with ExitStack() as resources:
            return self._handle(job, stop_event=stop_event, resources=resources)

    def _handle(self, job: dict, *, stop_event, resources) -> dict:
        job_started = time.perf_counter()
        check_stop(stop_event)
        if not isinstance(job, dict):
            raise InputError("job must contain an input object")
        request = GenerationRequest.parse(job.get("input", {}))
        try:
            recovery = open_job(job)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            if isinstance(error, RecoveryError):
                raise
            raise RecoveryError('Recovery metadata could not be read. Inference was not retried.') from error
        if recovery:
            directory, manifest = recovery
            model = {"id": self.settings.model_id, "revision": self.settings.model_revision}
            if "model" in manifest and manifest["model"] != model:
                raise RecoveryError("Recovery job belongs to a different model revision")
            if "model" not in manifest:
                manifest["model"] = model
                _commit_metadata(directory, manifest)
        try:
            delivered = delivery_output(job, recovery) if recovery else None
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise RecoveryError('Committed delivery could not be validated. Inference was not retried; repair the outbox.') from error
        if delivered is not None:
            return delivered
        if recovery:
            directory, manifest = recovery
            if "resolved_seed" in manifest:
                raw_seed = job.get('input', {}).get('seed', -1)
                seed_specified = raw_seed != -1 and raw_seed != "-1"
                if request.seeds is None and seed_specified and request.seed != manifest['resolved_seed']:
                    raise RecoveryError('Resolved recovery seed differs from the submitted request. Inference was not retried.')
                if request.seeds is None:
                    request = replace(request, seed=manifest["resolved_seed"])
            else:
                manifest["resolved_seed"] = request.seed
                _commit_metadata(directory, manifest)
            dims = manifest.get("resolved_dimensions")
            if request.auto_aspect_ratio and isinstance(dims, list) and len(dims) == 2 and all(type(x) is int for x in dims):
                request = replace(request, width=dims[0], height=dims[1])
        completed = declared_seeds(recovery, request)
        cache = load_result(recovery, request,
            {'id': self.settings.model_id, 'revision': self.settings.model_revision},
            min(self.settings.max_output_bytes, MAX_INLINE_BYTES) - OUTPUT_ENVELOPE_HEADROOM,
            stop_event=stop_event)
        if cache.output is not None:
            return cache.output
        seeds = request.resolved_seeds()
        originals, unavailable = read_originals(recovery, request, resources, stop_event=stop_event)
        if unavailable and not originals:
            raise RecoveryError('No usable saved originals are available. Unavailable seeds: ' +
                ', '.join(map(str, unavailable)) + '. Inference was not retried; repair the recovery files.')
        missing = [seed for seed in seeds if seed not in completed]
        needs_inference = bool(missing) and not cache.invalid and not unavailable
        if cache.invalid and not completed:
            raise InputError(
                'The result cache is damaged and no saved originals are available. Inference was not retried.',
                code='RECOVERY_CORRUPT',
            )
        actual_steps = len(request.sigmas) if request.sigmas else (self.sampling_steps or request.steps)
        native_steps_override = bool(
            not request.sigmas and self.sampling_steps and request.steps_explicit and request.steps != self.sampling_steps
        )
        if actual_steps != request.steps:
            logger.info("Native checkpoint schedule: requested %d steps, actual %d; request passed unchanged",
                        request.steps, actual_steps)
        decoded_at = time.perf_counter()
        references = decode_images(request.images) if needs_inference else []
        decode_refs_seconds = time.perf_counter() - decoded_at
        if request.auto_aspect_ratio and references:
            auto_w, auto_h = auto_dimensions_from_reference(*references[-1].size, request.output_resolution)
            request = replace(request, width=auto_w, height=auto_h)
            if recovery:
                directory, manifest = recovery
                if manifest.get("resolved_dimensions") != [auto_w, auto_h]:
                    manifest["resolved_dimensions"] = [auto_w, auto_h]
                    _commit_metadata(directory, manifest)
        logger.info("[JOB %s] INPUT: %dx%d%s, outputs=%d, seeds=%s, steps=%d (req=%d%s), CFG=%s, format=%s(q=%d), transparent=%s(wrap=%s), refs=%d(res=%d), policy=%s, kv_cache=%s%s, decode=%.3fs",
                    job.get("id", "unspecified_job"), request.width, request.height,
                    " [auto]" if request.auto_aspect_ratio else "",
                    request.num_images, seeds, actual_steps, request.steps,
                    f", sigmas={len(request.sigmas)}" if request.sigmas else "",
                    request.true_cfg_scale, request.output_format, request.quality,
                    request.transparent, request.transparent_prompt_wrap,
                    len(references), request.output_resolution, request.delivery_policy,
                    request.use_kv_cache,
                    f", client_req={request.client_request_id}" if request.client_request_id else "",
                    decode_refs_seconds)
        kwargs = {
            "prompt": request.effective_prompt, "width": request.width, "height": request.height,
            "num_inference_steps": len(request.sigmas) if request.sigmas else request.steps,
            "true_cfg_scale": request.true_cfg_scale,
            "output_resolution": request.output_resolution, "use_kv_cache": request.use_kv_cache,
        }
        if request.sigmas:
            kwargs["sigmas"] = list(request.sigmas)
        if references:
            kwargs["image"] = references  # One flat reference set shared by all outputs.
        if request.negative_prompt is not None:
            kwargs["negative_prompt"] = request.negative_prompt
        request_summary = {
            "width": request.width,
            "height": request.height,
            "steps_requested": request.steps,
            "steps_executed": actual_steps,
            "transparent": request.transparent,
            "output_format": request.output_format,
            "reference_count": len(request.images),
            "delivery_policy": request.delivery_policy,
            "prompt_sha256": hashlib.sha256(request.prompt.encode("utf-8")).hexdigest()[:16],
        }
        if request.client_request_id is not None:
            request_summary["client_request_id"] = request.client_request_id
        result = {
            "model": self.settings.model_id,
            "revision": self.settings.model_revision,
            "parameters": {"num_inference_steps": actual_steps, "true_cfg_scale": request.true_cfg_scale,
                           "output_resolution": request.output_resolution, "use_kv_cache": request.use_kv_cache,
                           "transparent": request.transparent},
            "images": [],
            "request_summary": request_summary,
            "execution": {
                "route": "not started",
                "batch_plan": [],
                "offload": self.settings.offload,
                "cache_hit": "none",
            },
            "timings": {
                "lock_wait_s": 0.0,
                "decode_refs_s": round(decode_refs_seconds, 3),
                "preflight_s": 0.0,
                "inference_s": 0.0,
                "encoding_s": 0.0,
                "fit_s": 999.999,
                "total_s": 9999.999,
            },
        }
        if unavailable:
            result['delivery'] = dict(warnings=[
                'Saved originals are unavailable for seeds: ' + ', '.join(map(str, unavailable)) +
                '. Repair or recover the original files; no inference was retried.'],
                recovery_errors=[dict(seed=str(seed), reason=reason) for seed, reason in unavailable.items()],
                seeds=seed_outcomes(request, completed, set(), completed - unavailable.keys(), unavailable=unavailable))
        if native_steps_override:
            result.setdefault('delivery', {}).setdefault('warnings', []).append(
                f"Model uses a native {self.sampling_steps}-step schedule; requested {request.steps} steps was overridden."
            )
        started = time.perf_counter()
        job_id = job.get("id", "unspecified_job")
        route = "not started"
        stats = None
        groups = []
        inference_seconds = encoding_seconds = preflight_seconds = fit_seconds = 0.0
        response_bytes = 0
        succeeded = False
        stopped = False
        generation_failed = False
        failed_seeds = []
        refresh_worker = False
        encoded = []
        recovery_errors = []
        for image, seed in originals:
            if not self._encode_pixels(encoded, image, seed, request):
                failed_seeds.append(seed)
        @contextmanager
        def _inference_lock():
            while not self._lock.acquire(timeout=0.05):
                check_stop(stop_event)
            try:
                check_stop(stop_event)
                yield
            finally:
                self._lock.release()

        with _inference_lock() if needs_inference else nullcontext():
            lock_wait = time.perf_counter() - started
            logger.info("[JOB %s] Inference lock acquired after %.3fs", job_id, lock_wait)
            try:
                check_stop(stop_event)
                # A broken deployment limit must fail before any GPU work.
                self._check_output_size({**result, "inference_seconds": 0.0})
                if needs_inference and self.preflight is not None:
                    preflight_at = time.perf_counter()
                    self.preflight(request, references)
                    preflight_seconds = time.perf_counter() - preflight_at
                # Observe available memory only after the previous job has
                # relinquished the shared mutable pipeline.
                can_parallel = False
                if needs_inference:
                    _, can_parallel = self.check_memory(replace(request, num_images=len(missing)), references)
                # Encoded response size is handled after inference by _fit_output;
                # only the phase memory budgets determine the generation route.
                route = ("parallel" if can_parallel else "sequential") if needs_inference else "recovery"
                logger.info("[JOB %s] GENERATION START: route=%s, outputs=%d, steps=%d, offload=%s",
                            job_id, route, request.num_images, actual_steps, self.settings.offload)
                context = self.job_context() if needs_inference and self.job_context is not None else nullcontext()
                with context as stats:
                    groups = ([missing] if can_parallel else [[seed] for seed in missing]) if needs_inference else []
                    if not groups and originals:
                        candidate = {**result, "images": encoded.copy(), "inference_seconds": 0.0}
                        response_bytes = self._fit_output(candidate, originals, request, stop_event=stop_event)
                        result = candidate
                        failed_seeds = [seed for seed in failed_seeds
                                        if seed not in {image['seed'] for image in result['images']}]
                        generation_failed = bool(failed_seeds)
                        try:
                            save_result(recovery, result, enabled=cache.writable and not unavailable)
                        except Exception:
                            logger.exception("Recovery storage failed for the fitted result")
                            recovery_errors.append("result")
                    pending_groups = list(groups)
                    index = 0
                    while pending_groups:
                        group = pending_groups.pop(0)
                        index += 1
                        total_groups = index + len(pending_groups)
                        check_stop(stop_event)
                        logger.info("[JOB %s] Generation pass %d/%d: %d image(s), seeds=%s",
                                    job_id, index, total_groups, len(group), group)
                        pipeline_returned = False
                        try:
                            call_kwargs = dict(kwargs)
                            if stop_event is not None:
                                call_kwargs["stop_event"] = stop_event
                            if can_parallel:
                                # Encode a scalar prompt once, then repeat embeddings.
                                call_kwargs["num_images_per_prompt"] = len(group)
                                generator = [self.generator_factory(seed) for seed in group]
                            else:
                                generator = self.generator_factory(group[0])
                            inference_at = time.perf_counter()
                            try:
                                output = self.pipeline(**call_kwargs, generator=generator)
                                pipeline_returned = True
                            finally:
                                call_seconds = time.perf_counter() - inference_at
                                inference_seconds += call_seconds
                            logger.info("[JOB %s] Generation pass %d/%d finished: images=%d, elapsed=%.3fs",
                                        job_id, index, total_groups, len(group), call_seconds)
                            encoding_at = time.perf_counter()
                            try:
                                failed_seeds = list(dict.fromkeys([*failed_seeds,
                                    *(self._append_images(encoded, output, group, request, originals,
                                                         recovery, recovery_errors) or [])]))
                                if failed_seeds and not originals:
                                    raise InputError(f"Could not encode output seeds {failed_seeds}", code="ENCODING_FAILED")
                                # Fit each pass from original encodings. A previously shrunken
                                # image can otherwise leave a later image at full resolution.
                                candidate = {**result, "images": encoded.copy(),
                                             "inference_seconds": round(inference_seconds, 3)}
                                response_bytes = self._fit_output(candidate, originals, request,
                                                                  final=not pending_groups,
                                                                  generation_failed=bool(failed_seeds), stop_event=stop_event)
                                result = candidate
                                failed_seeds = [seed for seed in (failed_seeds or [])
                                                if seed not in {image["seed"] for image in result["images"]}]
                                check_stop(stop_event)
                                if failed_seeds:
                                    generation_failed = True
                                    break
                            finally:
                                encoding_seconds += time.perf_counter() - encoding_at
                                del output
                        except GenerationStopped:
                            raise
                        except Exception as error:
                            if can_parallel and len(group) > 1 and not pipeline_returned and _is_cuda_oom(error):
                                logger.warning(
                                    "[JOB %s] Parallel batch=%d hit CUDA OOM; clearing CUDA cache and falling back to sequential execution",
                                    job_id, len(group),
                                )
                                _clear_cuda_cache()
                                can_parallel = False
                                route = "sequential"
                                warnings.append("Parallel batch hit CUDA OOM; automatically fell back to sequential generation.")
                                pending_groups = [[seed] for seed in group] + pending_groups
                                index = 0
                                continue
                            if not result["images"]:
                                raise
                            generation_failed = True
                            refresh_worker = not pipeline_returned and not isinstance(error, InputError)
                            logger.exception("[JOB %s] Generation pass %d failed; delivering prior images",
                                             job_id, index)
                            break
                        if len(result["images"]) < len(originals):
                            logger.warning("[JOB %s] Partial delivery: keeping %d of %d generated images; "
                                           "remaining generation passes skipped to avoid wasting compute",
                                           job_id, len(result["images"]), len(originals))
                            break
                check_stop(stop_event)
                if generation_failed:
                    # Retry only the CPU packing of already-produced images. Ask the SDK
                    # to refresh the worker after it delivers the partial response.
                    if refresh_worker:
                        result["refresh_worker"] = True
                    count = len(result["images"])
                    delivery = result.setdefault("delivery", {
                        "requested_images": request.num_images,
                        "returned_images": count,
                        "partial": count < request.num_images,
                        "warnings": [],
                    })
                    delivery["partial"] = count < request.num_images
                    warning = (f"Returned {count} of {request.num_images} requested images after a generation pass failed. "
                               "No inference was retried.")
                    if warning not in delivery["warnings"]:
                        delivery["warnings"].append(warning)
                    if failed_seeds:
                        delivery["warnings"].append(f"Could not encode seeds: {', '.join(map(str, failed_seeds))}.")
                    response_bytes = json_bytes(result)
                if recovery_errors:
                    delivery = result.setdefault("delivery", {
                        "requested_images": request.num_images,
                        "returned_images": len(result["images"]),
                        "partial": len(result["images"]) < request.num_images,
                        "warnings": [],
                    })
                    delivery["warnings"].append("Recovery storage failed for this job. Download the inline results.")
                    response_bytes = json_bytes(result)
                failed_seeds = failed_seeds or []
                generated = {seed for _, seed in originals} | set(failed_seeds) | set(unavailable)
                saved = {entry["seed"] for entry in recovery[1]["images"]} if recovery else set()
                saved.difference_update(unavailable)
                result.setdefault("delivery", {}).update(
                    requested_images=request.num_images,
                    returned_images=len(result["images"]),
                    partial=len(result["images"]) < request.num_images,
                    seeds=seed_outcomes(request, generated,
                        {image["seed"] for image in result["images"]}, saved, failed_seeds, unavailable))
                execution = {
                    "route": route,
                    "batch_plan": [len(group) for group in groups],
                    "offload": self.settings.offload,
                    "cache_hit": "originals" if (not needs_inference and originals) else "none",
                }
                if isinstance(stats, dict):
                    if "allocated" in stats:
                        execution["peak_allocated_bytes"] = stats["allocated"]
                    if "reserved" in stats:
                        execution["peak_reserved_bytes"] = stats["reserved"]
                if request.sigmas:
                    execution["actual_sigmas"] = list(request.sigmas)
                result["execution"] = execution
                fit_at = time.perf_counter()
                result["timings"] = {
                    "lock_wait_s": round(lock_wait, 3),
                    "decode_refs_s": round(decode_refs_seconds, 3),
                    "preflight_s": round(preflight_seconds, 3),
                    "inference_s": round(inference_seconds, 3),
                    "encoding_s": round(encoding_seconds, 3),
                    "fit_s": 999.999,
                    "total_s": 9999.999,
                }
                # Repack after final warnings, per-seed metadata, and telemetry.
                response_bytes = self._fit_output(result, originals, request,
                    generation_failed=generation_failed, stop_event=stop_event)
                fit_seconds = time.perf_counter() - fit_at
                result["timings"]["fit_s"] = round(fit_seconds, 3)
                result["timings"]["total_s"] = round(time.perf_counter() - job_started, 3)
                response_bytes = json_bytes(result)
                if recovery and len(generated) == request.num_images and not recovery_errors and not unavailable:
                    try:
                        save_result(recovery, result, enabled=cache.writable)
                    except OSError:
                        logger.exception("Could not save final recovery result")
                check_stop(stop_event)
                succeeded = True
            except GenerationStopped as error:
                stopped = True
                # Unwound inference frames can otherwise hold tensors through cleanup.
                traceback.clear_frames(error.__traceback__)
                raise
            finally:
                if needs_inference and self.release_memory is not None:
                    try:
                        self.release_memory()
                    except Exception:
                        logger.exception("Post-job memory cleanup failed")
                peaks = ("allocated=%.2f GiB, reserved=%.2f GiB" % (stats["allocated"] / GIB, stats["reserved"] / GIB)
                         if isinstance(stats, dict) and {"allocated", "reserved"} <= stats.keys() else "unavailable")
                delivered_desc = ", ".join(
                    f"seed={img['seed']}({img['width']}x{img['height']} {img['mime_type']})"
                    for img in result.get("images", [])
                ) or "none"
                warnings_list = result.get("delivery", {}).get("warnings", [])
                logger.log(logging.INFO if succeeded or stopped else logging.WARNING,
                           "[JOB %s] %s: route=%s, batch=%s, images=%d/%d [%s], "
                           "elapsed=%.3fs (lock_wait=%.3fs, decode=%.3fs, preflight=%.3fs, pipeline=%.3fs, encoding=%.3fs, fit=%.3fs), "
                           "peak VRAM %s, response=%d bytes%s",
                           job_id, "STOPPED" if stopped else "COMPLETE" if succeeded else "FAILED",
                           route, [len(g) for g in groups], len(result["images"]),
                           request.num_images, delivered_desc,
                           time.perf_counter() - job_started, lock_wait, decode_refs_seconds,
                           preflight_seconds, inference_seconds, encoding_seconds, fit_seconds,
                           peaks, response_bytes,
                           f", warnings={warnings_list}" if warnings_list else "")
        return result
