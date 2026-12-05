# Worker verification and recovery status

Documentation refreshed **2026-12-05**. The latest completed local validity audit
is **2026-12-04**; its worker suite passed **223 tests**. This update does not
represent a new GPU run or publication of the local worker fixes.

## Current behavior and regression coverage

| Invariant | Permanent tests |
| --- | --- |
| Commit the final upload envelope before transmission; surface failure; retry delivery without entering the handler again | [Outbox and fresh-process replay](../tests/test_delivery_outbox.py), [SDK callback boundaries](../tests/test_sdk_delivery.py) |
| A failed manifest commit cannot promise a saved seed; validate/adopt interrupted per-image journals | [Recovery commit](../tests/test_recovery_commit.py) |
| Operator exports hold the shared job lock through the final export manifest | [Export/prune interleaving](../tests/test_recovery_export.py) |
| Already-fitting encodings do not require scratch space | [Scratch independence](../tests/test_transport_scratch.py) |
| Cancel a duplicate waiting for a job lock without releasing its owner | [Cancellation-aware locks](../tests/test_lock_cancellation.py) |
| Complete saved-original replay bypasses inference-only hooks; encoder failures retain CPU fallback | [Original replay](../tests/test_saved_replay.py) |
| Validate or quarantine damaged derived caches; isolate damaged originals and return healthy siblings without regeneration | [Result cache](../tests/test_result_cache.py), [Damaged originals](../tests/test_damaged_replay.py) |
| Journal received bytes before local decoding; restart/decode offline with exact endpoint/job/seed identity | [CLI received response](../tests/test_cli_received.py) |
| Fit the union of verified originals and retained inline pixels after opt-in HTTP 413; preserve original save flags and immutable replay | [Repacking candidates and uploads](../tests/test_repack_candidates.py) |
| Consult committed delivery before decoding, admission or inference, including after process restart | [All committed states and fresh processes](../tests/test_delivery_outbox.py) |
| Keep exact integer seed transport and 63-bit wrap | [Paired UI wire fixtures](../tests/test_seed_wire.py) |
| Keep supported text-encoder placement before latent preparation/output | [Runtime ordering](../tests/test_runtime.py) |

The broader suite also covers request validation, cancellation, memory admission,
cache-only startup, Base/Turbo selection, transport fitting and packaging. Tests
use deterministic CPU pixels, actual Pillow encoders, installed Runpod SDK code,
temporary recovery files and controlled HTTP failures. They do not load a GPU model.

## Running the CPU suite

From the worker checkout:

```sh
uv run --no-project --with 'Pillow==12.3.0' --with 'runpod==1.12.0' \
  --with 'huggingface-hub==1.32.0' --with 'numpy==2.2.6' \
  python -m unittest discover -s tests -v
```

With the required dependencies already installed, use `python -m unittest discover
-s tests -v`. The paired UI checkout is optional; one fixture-parity check skips
when that checkout is absent. These commands make no paid provider submissions.

## What the independent validity review established

All 40 worker/UI cycles were reviewed. Cycles 021, 027 and 033 remain rejected
hypotheses. Forty-eight current controls passed; 44 deliberately defective/order
counterexamples failed and four valid alternatives or normal-waiter controls
passed. Five test-oracle problems were repaired rather than counting their
earlier green results as proof. Worker-specific improvements count actual handler
entries, admit legitimate lock waiters, assert corrupted response data before
diagnostics, and observe replay memory admission independently of SDK errors.

In the combined workspace, `cycles/VALIDITY.md` contains the per-cycle verdicts
and `cycles/validity/audit-index.json` indexes 137 selected logs with verified
hashes. Exact dirty-source replay is incomplete for UI cycles 005/019/023/034;
that limitation does not become a claimed historical pass.

## Deployment and live evidence boundary

The worker fixes are local working-tree changes. The completed audit neither
published their container image nor proved that an existing live worker runs them.
The WebUI was deployed separately on 2026-12-03; its configuration/browser checks
sent no generation requests.

Recorded endpoint configuration on that date selected one nominal 48-GiB
`AMPERE_48` GPU and maximum one worker for both Base and Turbo. The checked-in Hub
listing and Hub test still specify 80-GB hardware; those defaults do not describe
the two endpoint allocations. Read startup logs to identify an actual allocated
GPU and free CUDA memory. No measured GPU peaks, image-quality result or billing
savings follow from the CPU tests or the analytical 48-case VRAM matrix.

Serverless startup requires writable recovery storage. Operators must also ensure
that the backing filesystem survives replacement and supports atomic rename,
fsync and POSIX locks; a successful write probe alone cannot establish that.
The optional `QWEN_REPACK_ON_413` path is disabled by default and still needs
verification against the deployed callback. Local fresh-process, corrupt-storage
and receiver-acceptance fixtures already exist.

See [worker operation and recovery](../README.md#recovery-storage),
[current versus historical risk review](RUNPOD_RISK_REVIEW.md),
[model selection](turbo.md), and [GPU measurement protocol](VRAM_MEASUREMENT.md).
