"""Build V4.1 image preprocessing from HF config.json.

HF config.json owns patch_size, downsample_ratio, max_image_tokens, min_pixels,
max_wh_ratio and image_token_id. RGB normalization (mean/std=0.5) and BF16 output
are fixed properties of the V4.1 image processor, with no corresponding HF key.
Model-side baked normalization and worker preprocessing use this same factory.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ._processor_runtime import invoke as _dao_invoke


def validate_vision_config(config: Mapping[str, Any]) -> None:
    """Validate the supported vision layout before loading weights or images."""
    return _dao_invoke(globals(), "validate_vision_config", locals())


def load_processor_config(model_path: str | Path) -> dict[str, Any]:
    """Read and validate required HF image geometry and token settings."""
    return _dao_invoke(globals(), "load_processor_config", locals())


def build_mm_processor(config: Mapping[str, Any]) -> Any:
    """Instantiate the segment processors with HF-derived image settings."""
    return _dao_invoke(globals(), "build_mm_processor", locals())
