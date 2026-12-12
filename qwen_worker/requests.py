"""Validate requests before decoding images or doing GPU work."""

import math
import re
import secrets
from dataclasses import dataclass
from typing import Any

ASPECT_RATIOS = {
    "1:1": (2048, 2048),
    "4:3": (2400, 1792),
    "3:4": (1792, 2400),
    "3:2": (2528, 1696),
    "2:3": (1696, 2528),
    "16:9": (2752, 1536),
    "9:16": (1536, 2752),
}
DELIVERY_POLICIES = {"fit", "strict", "lossless_only", "no_resize", "no_partial"}
MAX_SEED = 2**63 - 1
# Random seeds (seed=-1) stay within IEEE-754 float64 exact integer range so
# upstream JSON gateways (such as RunPod's /status endpoint) never round them.
MAX_SAFE_JSON_SEED = 2**53 - 1
MAX_INPUT_CHARS = 10_000_000
_DECIMAL_INT = re.compile(r"^-?(?:0|[1-9][0-9]*)$")
_CLIENT_REQUEST_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")


class InputError(ValueError):
    """A request the client can correct without restarting the worker."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "VALIDATION_ERROR",
        details: dict[str, Any] | None = None,
        retryable: bool = False,
    ):
        super().__init__(message)
        self.code = code
        self.details = details
        self.retryable = retryable


def integer(data: dict, key: str, default: int, minimum: int, maximum: int) -> int:
    value = data.get(key, default)
    if type(value) is not int or not minimum <= value <= maximum:
        raise InputError(f"{key} must be an integer between {minimum} and {maximum}")
    return value


def parse_seed(value: Any, field: str, *, allow_random: bool = False) -> int:
    minimum = -1 if allow_random else 0
    if type(value) is int:
        parsed = value
    elif isinstance(value, str) and _DECIMAL_INT.fullmatch(value):
        parsed = int(value)
    else:
        raise InputError(f"{field} must be an integer between {minimum} and {MAX_SEED}")
    if not minimum <= parsed <= MAX_SEED:
        raise InputError(f"{field} must be an integer between {minimum} and {MAX_SEED}")
    return parsed


def validate_utf8(value: str, field: str) -> None:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise InputError(f"{field} must contain valid Unicode text") from exc


def auto_dimensions_from_reference(ref_width: int, ref_height: int, resolution: int) -> tuple[int, int]:
    """Derive legal output dimensions matching a reference aspect ratio at resolution**2."""
    ratio = ref_width / ref_height
    target_area = min(resolution * resolution, 4_500_000)
    raw_width = math.sqrt(target_area * ratio)
    raw_height = raw_width / ratio
    width = max(256, min(4096, round(raw_width / 32) * 32))
    height = max(256, min(4096, round(raw_height / 32) * 32))
    while width * height > 4_500_000:
        if width >= height and width > 256:
            width -= 32
        elif height > 256:
            height -= 32
        else:
            break
    return width, height


@dataclass(frozen=True)
class GenerationRequest:
    prompt: str
    width: int
    height: int
    steps: int
    seed: int
    num_images: int
    images: tuple[str, ...]
    transparent: bool
    output_format: str
    quality: int
    true_cfg_scale: float
    negative_prompt: str | None
    output_resolution: int
    use_kv_cache: bool
    seeds: tuple[int, ...] | None = None
    sigmas: tuple[float, ...] | None = None
    transparent_prompt_wrap: bool = True
    delivery_policy: str = "fit"
    client_request_id: str | None = None
    auto_aspect_ratio: bool = False
    steps_explicit: bool = True

    def resolved_seeds(self) -> list[int]:
        if self.seeds is not None:
            return list(self.seeds)
        return [(self.seed + i) % (MAX_SEED + 1) for i in range(self.num_images)]

    @classmethod
    def parse(cls, data: Any) -> "GenerationRequest":
        if not isinstance(data, dict):
            raise InputError("input must be a JSON object")
        allowed = {
            "prompt",
            "width",
            "height",
            "aspect_ratio",
            "num_inference_steps",
            "seed",
            "seeds",
            "num_images",
            "images",
            "transparent",
            "transparent_prompt_wrap",
            "output_format",
            "quality",
            "true_cfg_scale",
            "negative_prompt",
            "output_resolution",
            "reference_resolution",
            "use_kv_cache",
            "sigmas",
            "delivery_policy",
            "client_request_id",
        }
        unknown = set(data) - allowed
        if unknown:
            raise InputError(f"Unknown input fields: {', '.join(sorted(unknown))}")
        prompt = data.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 20_000:
            raise InputError("prompt must contain 1 to 20000 characters")
        validate_utf8(prompt, "prompt")
        images = data.get("images", [])
        if not isinstance(images, list) or len(images) > 10:
            raise InputError("images must be a list of up to 10 base64 images or image data URIs")
        if any(not isinstance(item, str) or not item for item in images):
            raise InputError("Every images entry must be a non-empty base64 string")
        if sum(map(len, images)) > MAX_INPUT_CHARS:
            raise InputError(f"Combined base64 reference images exceed {MAX_INPUT_CHARS} characters (10MB)")

        auto_aspect_ratio = False
        if "aspect_ratio" in data:
            ratio = data["aspect_ratio"]
            if "width" in data or "height" in data:
                raise InputError("Use aspect_ratio or width/height, not both")
            if ratio == "auto":
                if not images:
                    raise InputError("aspect_ratio='auto' requires at least one reference image")
                auto_aspect_ratio = True
                width, height = 1024, 1024
            elif isinstance(ratio, str) and ratio in ASPECT_RATIOS:
                width, height = ASPECT_RATIOS[ratio]
            else:
                raise InputError(f"aspect_ratio must be 'auto' or one of {', '.join(ASPECT_RATIOS)}")
        else:
            if ("width" in data) != ("height" in data):
                raise InputError("width and height must be supplied together")
            width = integer(data, "width", 1024, 256, 4096)
            height = integer(data, "height", 1024, 256, 4096)
        if width % 32 or height % 32:
            raise InputError("width and height must be multiples of 32")
        if width * height > 4_500_000:
            raise InputError("Output dimensions must total at most 4500000 pixels")

        transparent = data.get("transparent", False)
        if type(transparent) is not bool:
            raise InputError("transparent must be a boolean")
        transparent_prompt_wrap = data.get("transparent_prompt_wrap", True)
        if type(transparent_prompt_wrap) is not bool:
            raise InputError("transparent_prompt_wrap must be a boolean")
        output_format = data.get("output_format", "png")
        if output_format not in ("png", "webp", "jpeg"):
            raise InputError("output_format must be png, webp, or jpeg")
        if transparent and output_format == "jpeg":
            raise InputError("Transparent output requires png or webp")

        cfg = data.get("true_cfg_scale", 1.0)
        if type(cfg) not in {float, int} or not 1 <= cfg <= 20 or not math.isfinite(cfg):
            raise InputError("true_cfg_scale must be a finite number between 1 and 20")
        negative = data.get("negative_prompt")
        if negative is not None and (not isinstance(negative, str) or len(negative) > 20_000):
            raise InputError("negative_prompt must be a string of at most 20000 characters")
        if negative is not None:
            validate_utf8(negative, "negative_prompt")
        if negative is not None and cfg <= 1:
            if negative == "":
                negative = None
            else:
                raise InputError("negative_prompt requires true_cfg_scale greater than 1")
        if cfg > 1 and negative is None:
            negative = ""

        has_out_res = "output_resolution" in data
        has_ref_res = "reference_resolution" in data
        if has_out_res and has_ref_res:
            out_res = integer(data, "output_resolution", 1024, 512, 2048)
            ref_res = integer(data, "reference_resolution", 1024, 512, 2048)
            if out_res != ref_res:
                raise InputError("output_resolution and reference_resolution must match when both are supplied")
            resolution = out_res
        elif has_ref_res:
            resolution = integer(data, "reference_resolution", 1024, 512, 2048)
        else:
            resolution = integer(data, "output_resolution", 1024, 512, 2048)
        if resolution % 64 != 0:
            raise InputError("output_resolution must be a multiple of 64 between 512 and 2048")

        use_kv_cache = data.get("use_kv_cache", True)
        if type(use_kv_cache) is not bool:
            raise InputError("use_kv_cache must be a boolean")

        parsed_seeds: tuple[int, ...] | None = None
        if "seeds" in data:
            if "seed" in data:
                raise InputError("Use seed or seeds, not both")
            raw_seeds = data["seeds"]
            if not isinstance(raw_seeds, list) or not 1 <= len(raw_seeds) <= 4:
                raise InputError("seeds must be a list of 1 to 4 integers")
            seed_list = [parse_seed(item, "seeds", allow_random=False) for item in raw_seeds]
            if len(set(seed_list)) != len(seed_list):
                raise InputError("seeds entries must be unique")
            if "num_images" in data:
                num_images = integer(data, "num_images", len(seed_list), 1, 4)
                if num_images != len(seed_list):
                    raise InputError("num_images must match len(seeds) when both are supplied")
            else:
                num_images = len(seed_list)
            seed = seed_list[0]
            parsed_seeds = tuple(seed_list)
        else:
            seed = parse_seed(data.get("seed", -1), "seed", allow_random=True)
            if seed == -1:
                seed = secrets.randbelow(MAX_SAFE_JSON_SEED + 1)
            num_images = integer(data, "num_images", 1, 1, 4)

        parsed_sigmas: tuple[float, ...] | None = None
        if "sigmas" in data and data["sigmas"] is not None:
            raw_sigmas = data["sigmas"]
            if not isinstance(raw_sigmas, list) or not 1 <= len(raw_sigmas) <= 100:
                raise InputError("sigmas must be a list of 1 to 100 numbers")
            values: list[float] = []
            for item in raw_sigmas:
                if type(item) not in {int, float} or not math.isfinite(item) or not (0.0 < float(item) <= 1.0):
                    raise InputError("sigmas values must be finite numbers in (0, 1]")
                values.append(float(item))
            if any(values[i] <= values[i + 1] for i in range(len(values) - 1)):
                raise InputError("sigmas must be strictly decreasing")
            parsed_sigmas = tuple(values)

        delivery_policy = data.get("delivery_policy", "fit")
        if not isinstance(delivery_policy, str) or delivery_policy not in DELIVERY_POLICIES:
            raise InputError(f"delivery_policy must be one of {', '.join(sorted(DELIVERY_POLICIES))}")

        client_request_id = data.get("client_request_id")
        if client_request_id is not None:
            if not isinstance(client_request_id, str) or not _CLIENT_REQUEST_ID.fullmatch(client_request_id):
                raise InputError("client_request_id must be 1 to 128 characters using letters, digits, or _.:-")

        steps_explicit = "num_inference_steps" in data
        steps = integer(data, "num_inference_steps", 40, 1, 100)

        return cls(
            prompt=prompt.strip(),
            width=width,
            height=height,
            steps=steps,
            seed=seed,
            num_images=num_images,
            images=tuple(images),
            transparent=transparent,
            output_format=output_format,
            quality=integer(data, "quality", 95, 1, 100),
            true_cfg_scale=float(cfg),
            negative_prompt=negative,
            output_resolution=resolution,
            use_kv_cache=use_kv_cache,
            seeds=parsed_seeds,
            sigmas=parsed_sigmas,
            transparent_prompt_wrap=transparent_prompt_wrap,
            delivery_policy=delivery_policy,
            client_request_id=client_request_id,
            auto_aspect_ratio=auto_aspect_ratio,
            steps_explicit=steps_explicit,
        )

    @property
    def effective_prompt(self) -> str:
        if self.transparent and self.transparent_prompt_wrap:
            return (
                f"This is an RGBA image with transparency. {self.prompt} "
                "The image has alpha channel and the background is transparent."
            )
        return self.prompt
