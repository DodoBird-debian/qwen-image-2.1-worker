# Qwen-Image-2.1 / Turbo Runpod Worker v0.0.1.2
[![Runpod](https://api.runpod.io/badge/DodoBird-debian/qwen-image-2.1-worker)](https://console.runpod.io/hub/listing/DodoBird-debian/qwen-image-2.1-worker)

One queue-based Runpod Serverless image for **Qwen/Qwen-Image-2.1** and
**Qwen/Qwen-Image-2.1-Turbo** (v0.0.1.2). It detects the complete cached model at
startup, loads one BF16 pipeline before accepting jobs and reuses it for text-to-image generation, image
editing with up to ten references, and transparent image generation.

## Current verification and delivery contract

Documentation refreshed **2026-12-05**. The completed local validity audit passed
**223 CPU tests**, including outbox failure/restart replay, lock cancellation,
corrupt-storage isolation, inline fallback and CLI capture. The tests exercise
actual Pillow/SDK paths with controlled pixels and HTTP failures; they do not
establish live GPU quality, performance or provider acceptance.
[Verification scope and commands](docs/VERIFICATION.md).

The current request schema remains compatible with the frozen baseline. Delivery
can change quality, dimensions or returned count, with exact per-seed outcomes;
explicit transparent requests retain alpha-capable encodings. Consumers must read
each returned seed/MIME/dimensions and `delivery`, rather than assume the requested
batch arrived unchanged. The local worker fixes have not been published as a new
image by the completed audit.

## Send a request

`RUNPOD_API_KEY` is needed by the client. The worker receives its queue credentials
from Runpod automatically.

```bash
export RUNPOD_API_KEY='your-key'
python scripts/client.py YOUR_ENDPOINT_ID --input examples/generate.json
```

PowerShell:

```powershell
$env:RUNPOD_API_KEY = 'your-key'
python scripts/client.py YOUR_ENDPOINT_ID --input examples/generate.json
```

The client submits to `/run`, waits on the returned job id, and saves images and
metadata under `outputs/<job-id>/`. A client timeout does not cancel the remote job.
Cold starts include pulling the container and loading the cached model. Production startup
is strictly cache-only: a missing, incomplete, unsupported, or ambiguous cache is fatal,
and no weights are downloaded by the serving process. Use `examples/smoke.json`
for a 512×512, eight-step boot test; it is not a
quality benchmark.

A minimal request:

```json
{
  "input": {
    "prompt": "A ceramic fox on a blue table, soft window light",
    "width": 1024,
    "height": 1024,
    "num_inference_steps": 40,
    "seed": 42,
    "output_format": "png"
  }
}
```

### Editing and transparency

Use local reference files with the client:

```bash
python scripts/client.py YOUR_ENDPOINT_ID --input examples/edit.json --image photo.png
python scripts/client.py YOUR_ENDPOINT_ID --input examples/edit.json --image first.png --image second.png
python scripts/client.py YOUR_ENDPOINT_ID --input examples/transparent.json
```

In raw API requests, `images` is a list of base64 strings or
`data:image/png;base64,...` data URIs. URL and filesystem inputs are not accepted by
the worker. Reference alpha is preserved. `transparent: true` applies Qwen's
recommended RGBA prompt format and requires PNG or WebP output. Transparency is a
model capability prompted through text; the worker does not synthesize an alpha mask.

### Input fields

| Field | Default / validation |
|---|---|
| `prompt` | Required non-empty string, at most 20,000 characters |
| `width`, `height` | 1024 each; supply both; multiples of 32 from 256 to 4096; total ≤4,500,000 pixels |
| `aspect_ratio` | Alternative to dimensions: 1:1, 4:3, 3:4, 3:2, 2:3, 16:9, 9:16; uses Qwen's native approximately 2K sizes |
| `num_inference_steps` | 40; integer 1–100, passed to Diffusers unchanged; a saved checkpoint sigma schedule takes precedence |
| `seed` | Random if omitted or -1; otherwise integer 0 to 2^63−1 |
| `num_images` | 1; integer 1–4; consecutive seeds, parallel only when phase estimates admit the batch |
| `images` | Empty; at most 10 references, combined base64 ≤10,000,000 characters; the entire `/run` JSON must also fit 10,000,000 bytes |
| `transparent` | false |
| `output_format` | png; png, webp, or jpeg |
| `quality` | 95; integer 1–100, used by JPEG and non-alpha WebP |
| `true_cfg_scale` | 1.0; finite number 1–20; values above 1 add a second transformer pass |
| `negative_prompt` | Requires `true_cfg_scale > 1`; omitted with CFG enabled becomes an empty string |
| `use_kv_cache` | true; set false to trade speed for lower reference-cache memory |
| `output_resolution` | 1024; 512, 1024, or 2048; controls reference preprocessing, independently of explicit output dimensions |

CPU offloading does not move the request KV cache to CPU. Multiple high-resolution
references can still exhaust VRAM; reduce `output_resolution` or disable `use_kv_cache`.
The cache setting is included in returned parameters because it can change BF16 results.

The actual pipeline uses `true_cfg_scale`, not `guidance_scale`. Unknown fields are
rejected to catch misspellings. Reference images are limited to 20 million pixels
each and 40 million pixels total, with aspect ratios at most 100:1; animations are rejected.
The aspect-ratio bound prevents upstream preprocessing from rounding a dimension to zero.

### Output

Generation routing uses only the existing conditioning, denoising, and decoding
VRAM budgets. A batch that fits all phases runs in parallel, regardless of output
format or predicted encoded size. If only one image fits, outputs run sequentially;
requests that cannot fit even one image are rejected before inference. Response
compression and the final serialized-byte limit are applied after generation.

Runpod wraps the worker result in its job `output` field:

```json
{
  "model": "Qwen/Qwen-Image-2.1",
  "revision": "790c92633540aa0cb11d9abf19eb46d861714758",
  "images": [
    {
      "image_base64": "...",
      "mime_type": "image/png",
      "width": 1024,
      "height": 1024,
      "seed": 42
    }
  ],
  "inference_seconds": 12.34
}
```

The time shown here is illustrative. PNG and alpha WebP preserve transparency;
JPEG composites alpha on white. The worker caps serialized inline output at
8,000,000 bytes, including base64 and JSON metadata, with 4,096 bytes reserved for
Runpod's envelope. The final check also enforces a hard ceiling of 10,000,000 bytes.
When a result is too large, the worker optimizes the encoding, lowers JPEG/WebP
quality if necessary, then proportionally resizes down to a minimum 256-pixel
short side (never enlarging smaller outputs). Non-transparent requests can also
use JPEG at progressively lower quality, down to 1; JPEG composites any source
alpha on white. Explicit `transparent: true` requests stay in PNG/WebP and can
return fewer images instead of flattening alpha. If the full batch still cannot fit, the worker returns the largest fitting
subset, preserving the selected images' seeds and order. It checks all subsets
and keeps each original encoding where the total budget allows. One response
can contain different dimensions or file formats. In sequential mode, a
transport-limited partial result stops remaining generation passes. If a later
pass fails, earlier valid images are returned as partial output when they fit,
and a runtime failure requests worker refresh after delivery. No inference is
retried.

A top-level `delivery` object reports `requested_images`, `returned_images`,
`partial`, and human-readable `warnings` when the worker reduces quality or
dimensions, changes format, flattens alpha, or returns fewer images. Its bytes
are included in the budget. Returned width, height, and MIME describe each
encoded image. Compression uses the original CPU pixels. Compression stages,
sizes, quality, and dimensions are logged. Clients that
map results onto an edit canvas must scale coordinates using the returned dimensions.
`scripts/client.py --decode response.json`
also decodes previously saved API results. The client uses Pillow to verify
each downloaded frame before saving it.

For serverless jobs, the SDK processes stop signals while inference runs in a
thread. The worker stops at the next denoising step or generation-pass
checkpoint and releases the pipeline resources before the SDK releases the
job slot. A GPU operation already in progress can finish before the stop takes
effect.

## Configuration

| Environment variable | Default / effect |
|---|---|
| `MODEL_ID` | Tests/explicit downloader only; defaults to `Qwen/Qwen-Image-2.1-Turbo`. Production ignores it and detects its cached model |
| `MODEL_REVISION` | Tests/explicit downloader only; defaults to the selected model’s pinned revision |
| `MODEL_PATH` | Optional complete local snapshot; production detects its variant from the Hub path or checkpoint metadata |
| `HF_HOME` | Automatic persistent-volume or container-cache path |
| `HF_TOKEN` | Optional, handled by huggingface_hub |
| `CPU_OFFLOAD` | `model` (default), `text_encoder`, `none`, or `sequential`; select from measured phase peaks on the target GPU |
| `VAE_TILING` | `true`; reduces decoding memory at large resolutions |
| `MEMORY_GUARD` | `true` (default); conservative phase estimates reject oversize jobs; does not guarantee freedom from OOM |
| `QWEN_RECOVERY_DIR` | Writable private shared recovery directory; serving startup requires it or a recognized `/runpod-volume` mount |
| `QWEN_REPACK_ON_413` | `false`; opt into one committed smaller replacement after a definitive HTTP 413; requires deployed-callback verification |

## Hardware and verification status

The checked-in Hub listing targets one 80 GB Ampere GPU; its Hub test selects an A100-SXM4-80GB. The two endpoint configurations recorded on 2026-12-03 instead selected one nominal 48-GiB `AMPERE_48` GPU and maximum one worker each. Listing defaults and endpoint selections are separate settings. This repository does not contain
reproducible evidence for the earlier GPU performance and stability claims, so
those claims have been removed. The current implementation has CPU regression
coverage; image quality, throughput and memory peaks need validation on the
deployment GPU. Smaller GPUs may need smaller requests or `sequential`
offload. The guard intentionally reserves whole component weights for
sequential offload until its submodule peaks have been measured.

Parallel KV storage grows with both image count and CFG branches. Sequential
outputs reuse prompt embeddings, image layout masks and deterministic reference
latents within the job; random target noise and denoising caches remain independent.
The encoder computes only the final unused language-logit position and disables
its autoregressive cache. VAE slicing bounds batch decode work per image.

### One image, either cached model

Both existing endpoints can use this branch and image. Keep each endpoint's
Runpod **Model** setting pointed at its own Base or Turbo checkpoint. At production
startup the worker scans known Hugging Face cache roots for these two repository
names, validates metadata and every referenced weight shard, and logs the selected
model, actual cached revision, and snapshot path before importing GPU libraries.
It does not check the endpoint name or use `MODEL_ID`/`MODEL_REVISION` to select a
production model; old selector environment values can remain without misrouting it.

No complete supported snapshot, broken shards/symlinks, or multiple complete
models/revisions causes a clear `[STARTUP FATAL]` before queue registration.
Duplicate copies of the same model/revision count once. Use `MODEL_PATH` to select
an explicit snapshot when managing a cache containing multiple revisions. The
model loader still validates tensor contents; file validation does not hash entire
weights or add a cold-start weight scan.

Serving remains offline and never downloads models. CPU offload, VRAM formulas,
VRAM-only parallel admission, the four-image limit, and response compression remain
unchanged. See [model selection and Turbo compatibility](docs/turbo.md).

To provision a cache yourself, use the explicit CPU-only downloader:

```bash
docker run --rm -v qwen-cache:/cache \
  -e MODEL_ID=Qwen/Qwen-Image-2.1 \
  -e MODEL_REVISION=790c92633540aa0cb11d9abf19eb46d861714758 \
  qwen-image-2.1-worker:0.0.1.2 python scripts/download_model.py
```

That command intentionally permits downloads. Omitting its model selectors uses
Turbo. Normal production startup never invokes it.

### Runpod Hub build tests

The Docker build has no endpoint cache to inspect. `[BUILD CHECK]` logs list both
supported models, the Turbo test default, and real pipeline API compatibility.
The subsequent Hub GPU test Pod uses `.runpod/tests.json`, which explicitly enables
`QWEN_HUB_TEST_PROVISION=true`. Only that explicit mode reads `MODEL_ID` and
`MODEL_REVISION`, provisions the selected checkpoint if needed, then starts the
same offline loader before accepting jobs.

- Missing or blank `MODEL_ID`: Turbo, pinned to
  `fc13ba1986fcb905854dc8de2f52eee395f49b5b`.
- `MODEL_ID=Qwen/Qwen-Image-2.1`: Base, pinned to
  `790c92633540aa0cb11d9abf19eb46d861714758` unless `MODEL_REVISION` is provided.
- Unsupported model selectors or invalid/missing model files: explicit fatal error,
  no queue registration and no fake success output.

The shared text, transparency, and edit smoke inputs use eight steps. To exercise
both models, run the suite separately with each test model configuration. One
Turbo test run does not establish a Base GPU inference result.

`QWEN_HUB_TEST_PROVISION` remains absent from production Hub settings and the
Dockerfile. Leave it unset on production endpoints. Test provisioning can spend
GPU time downloading if the test Pod has no cache; a complete cache hit avoids
another download. `[HUB TEST MODEL]` logs show whether selection came from the
environment or the Turbo default, plus the exact model and revision.

### Generation logs

Startup now logs SDK/library imports, cache validation, GPU setup, loading,
placement, process-to-ready time, and a source fingerprint. See
[cold-start findings and options](docs/cold-start.md) to distinguish container
initialization from Runpod queue/allocation delays. These are diagnostic changes;
no reduction in production cold-start time has been demonstrated here.

Each job logs dimensions, references, actual sequential/parallel routing, CPU
offload mode, pass number, and seeds. Denoising logs the first/last step and at
most one update per five seconds between them, with progress, elapsed time and an
estimated remaining time. The completion/failure summary includes total elapsed
time, lock wait, pipeline/encoding time, image count, response bytes, and peak
PyTorch CUDA allocated/reserved VRAM across **all** passes of the job. These are
allocator peaks, not device-wide driver/process memory measurements. Sequential
generation resets peak counters once per job, rather than once per image.

For example (illustrative values):

```text
[JOB example] GENERATION START: route=sequential, outputs=2, steps=40, offload=model
[JOB example] Generation pass 1/2: 1 image(s), seeds=[42]
[DENOISING] step 20/40 (50%), pipeline elapsed=29.00s, estimated remaining=29.00s
[JOB example] COMPLETE: route=sequential, images=2/2, elapsed=117.000s, lock_wait=0.000s, pipeline=115.000s, encoding=2.000s, peak VRAM allocated=16.37 GiB, reserved=16.54 GiB, response=4500000 bytes
```

The worker uses BF16 and requires an Ampere-or-newer CUDA GPU. It keeps one model
instance per process and serializes inference. CUDA OOM returns an actionable job
error and requests a worker restart. Other inference failures also reset the worker;
input errors keep the model warm.

## Verify a deployment

Container dependency check:

```bash
docker run --rm qwen-image-2.1-worker:0.0.1.2 python scripts/check_runtime.py
```

Real inference smoke test, on a Docker host with NVIDIA Container Toolkit:

```bash
docker run --rm --gpus all -v qwen-cache:/cache -v "$PWD/outputs:/outputs" \
  qwen-image-2.1-worker:0.0.1.2 python handler.py \
  --local examples/smoke.json --output-dir /outputs
```

Import checks do not demonstrate image quality or GPU memory use. Real GPU
inference and performance are not yet verified. Before production, run the smoke
request and representative editing/2K jobs on the chosen Runpod GPU.

## Source pins and model license

- [Qwen-Image-2.1-Turbo model and usage](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo)
- [Qwen-Image-2.1 model and usage](https://huggingface.co/Qwen/Qwen-Image-2.1)
- [Pinned model snapshot](https://huggingface.co/Qwen/Qwen-Image-2.1/tree/790c92633540aa0cb11d9abf19eb46d861714758)
- [Pinned Diffusers pipeline](https://github.com/huggingface/diffusers/blob/da1d3829cf08d4f329b526d89e17cc035c049d8d/src/diffusers/pipelines/qwenimage21/pipeline_qwenimage21.py)
- [Transformers 5.17.0](https://github.com/huggingface/transformers/releases/tag/v5.17.0)
- [Qwen Research License for model weights](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE)

The container pins its direct dependencies and the Diffusers source commit.
The build resolves transitive dependencies; record `pip freeze` and deploy an image
digest to reproduce the exact tested environment.

## Recovery storage

Serverless startup requires an access-restricted persistent shared filesystem.
Set `QWEN_RECOVERY_DIR` to its writable directory, mounted at the same location
on every worker of one endpoint. If `/runpod-volume` is recognized as a mounted
filesystem, the default is `/runpod-volume/qwen-recovery`. Without either, startup
fails before model loading and queue registration. Startup verifies atomic writes
and fsync; operators must provision storage that survives worker replacement.
The worker stores full-resolution
PNG files, request fingerprints, resolved seeds, and completed results there.
The filesystem must support atomic rename and cross-worker POSIX advisory locks.
These files contain generated images and job identifiers. Restrict access to
authorized operators and use encrypted storage where appropriate.

Each job directory is named by the SHA-256 hash of its Runpod job ID. Its
`manifest.json` lists the original images and their checksums. Replaying a job
reuses its committed delivery envelope before any inference, or continues from
recorded seeds when delivery has not yet been committed. Per-image journals allow
validated originals to be adopted after an interrupted aggregate manifest commit.
The storage
does not expire files automatically. To apply a 72-hour retention policy, first
preview the eligible inactive jobs and then run the same command with `--apply`.
The command skips jobs whose locks are held and keeps lock files for safe reuse.
Operator original exports hold that same lock in shared mode through their final
export manifest. Pruning and writers cannot replace their snapshot mid-export;
other read-only exports can proceed concurrently.

```sh
python -m qwen_worker.recovery --root /mnt/qwen-recovery --older-than-hours 72
python -m qwen_worker.recovery --root /mnt/qwen-recovery --older-than-hours 72 --apply
```

The CLI records outstanding submissions under `OUTPUT_DIR/.runpod/` before any
generation request. Use the same output directory and endpoint to resume
after an interrupted wait. If the submission response was lost, look up the
accepted ID in Runpod. Use `--discard-uncertain` only after checking that the
endpoint did not accept the request.

```sh
python scripts/client.py YOUR_ENDPOINT_ID --resume JOB_ID --output-dir outputs
python scripts/client.py --recover-worker JOB_ID --recovery-dir /mnt/qwen-recovery --output-dir recovered
```

The second command reads original PNGs from a private mount and verifies their
checksums. It works independently of Runpod status retention and uses the
operator's filesystem permissions.

The CLI commits each received image response before local decoding in
`OUTPUT_DIR/JOB_ID/received-SHA256.json`; `received.json` records its checksum and
job/endpoint identity. These bounded, output-only journals omit credentials and
request/reference echoes. An unsupported local codec does not discard its bytes:
`result.json` lists `unvalidated_images` separately from verified exports.
A mixed batch can finish collection once every returned image is captured; an
all-undecodable batch keeps its accepted-job receipt and reports the local error.
`--resume JOB_ID` checks the capture before making any status request, including
when the provider has expired the job. A captured response can be retried without
an API key, or decoded independently:

```sh
python scripts/client.py --decode outputs/JOB_ID/received.json --output-dir recovered
```

Keep the journal and received body files together. A checksum/identity failure
stops recovery without replacing the capture or querying/submitting remotely.
If a crash leaves one committed body before its journal pointer, resume verifies
and adopts it. Multiple body candidates require explicit `--decode` selection.

Every image-bearing final envelope is committed before upload in a
content-addressed `delivery-<sha256>.json` file. `delivery.json` records its checksum,
request identity and `ready`, `sending`, `acknowledged`, `uncertain` or `rejected`
state. Transient exhaustion is handled by the pinned SDK's delivery supervisor,
which retries only the same upload with backoff while retaining the job. It does
not run inference again. Cancellation retains the committed bytes; definitive
HTTP rejection is surfaced explicitly and requires operator handling. A later
execution of that job ID replays its saved body, including after process restart.
Retry waits can consume worker idle time until acknowledgement or cancellation.

An operator can also decode the protected final envelope itself when original
PNG recovery is unavailable. Use the body filename named in `delivery.json`:

```sh
python scripts/client.py --decode /mnt/qwen-recovery/JOB_HASH/delivery-BODY_SHA.json --output-dir recovered
```

The Hub test configuration uses `/tmp/qwen-hub-test-recovery` for disposable test
fixtures. Production needs the persistent mount described above. Local `--local`
execution can still write directly to its chosen output directory.

## Compression delivery metadata

Each successful result includes `delivery.seeds`, in request order. Seeds are
strings to preserve all 63 bits in clients. Each entry records `seed`, `generated`,
`returned`, `recovery_saved`, and `reason`. Reasons are `returned`, `size_limit`,
`encoding_failed`, `not_generated`, or `recovery_unavailable`. A saved original can be recovered using
the existing operator CLI and private recovery mount. The `images` array keeps
its existing inline base64 shape. Explicit transparent requests retain PNG or
WebP with alpha when fitting, including partial responses when needed.

The final SDK adapter is pinned to Runpod 1.12.0. `QWEN_REPACK_ON_413=true` enables
one smaller same-job payload after a definitive HTTP 413, using the union of
verified originals in `QWEN_RECOVERY_DIR` and retained inline output bytes.
Original pixels are preferred; an unsaved or damaged original can use bounded,
validated inline pixels for CPU fitting without more inference. Inline fallback
does not count as a saved original. A failed replacement commit retains the
previous immutable upload body. The default is disabled pending verification against the
deployed callback. The adapter saves the smaller payload before sending it and
uses that same payload across replay. Connection failures use bounded retries of
the same bytes. Ordinary fitting needs no new deployment setting.

## CPU result recovery regressions

Run the worker's normal unittest discovery to exercise compression, late
cancellation, concurrent replay, SDK delivery errors, and CLI restart recovery.
The transport suite also fits four real noisy image encodings and checks the
serialized response budget, every returned seed, and image decoding after one
pipeline call. The delivery tests use a simulated receiver and the installed SDK.
The CLI restart test launches separate processes against a loopback HTTP fixture.

```sh
uv run --no-project --with 'Pillow==12.3.0' --with 'runpod==1.12.0' \
  --with 'huggingface-hub==1.32.0' --with 'numpy==2.2.6' \
  python -m unittest discover -s tests
```

Compression follow-up work includes adaptive sizing from image byte pressure,
strict dominance checks when pruning candidates, and continuing the search after
a final size-accounting mismatch. Recovery retention is operator-managed and has
no client-visible expiry timestamp. The original encoder attempt is outside the
fitter's per-seed attempt counter. The optional 413 replacement still needs live
callback verification. Fresh-process, committed-state, corrupt-storage, and
receiver-acceptance regression fixtures already pass locally; see the
[verification guide](docs/VERIFICATION.md).

Saved-original replay validates each PNG independently. Missing or damaged originals
produce per-seed `recovery_unavailable` diagnostics; verified healthy siblings can
still return on CPU. No new inference runs while an original is unavailable, and
an all-unusable recovery error does not request a GPU worker refresh. Repair the
original accepted job storage before explicitly retrieving it again. Once an
immutable delivery body has been committed, redelivery retains that same body.

## Documentation

- [Verification, permanent tests and live evidence limits](docs/VERIFICATION.md)
- [Current and historical cost/failure review](docs/RUNPOD_RISK_REVIEW.md)
- [Base/Turbo model selection](docs/turbo.md)
- [Cold-start investigation](docs/cold-start.md)
- [Architecture and tensor specification](QWEN_IMAGE_2_1_ARCHITECTURE.md)
- [VRAM measurement protocol](docs/VRAM_MEASUREMENT.md) and [analytical matrix](docs/VRAM_COMPARISON.md)
