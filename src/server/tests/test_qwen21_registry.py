"""Integration seam and catalogue invariants for Qwen Image 2.1.

Verified against published Hugging Face repository Qwen/Qwen-Image-2.1.
Lightweight import: importing qds.registry must not import torch, diffusers, mlx,
mflux, or transformers.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from qds.admission import Admission
from qds.errors import APIError
from qds.registry import (
    BASE_SPECS_BY_KEY,
    capability_for,
    edit_enabled,
    parse_size,
)
from qds.settings import Settings


def test_qwen_image_21_catalogue_entry_exists_and_matches_published_specs():
    """Independent oracle for Qwen Image 2.1 catalogue entry."""
    assert "qwen-image-2.1" in BASE_SPECS_BY_KEY, "qwen-image-2.1 missing from BASE_SPECS_BY_KEY"
    spec = BASE_SPECS_BY_KEY["qwen-image-2.1"]

    # Invariants from published Hugging Face repo and brief
    assert spec.key == "qwen-image-2.1"
    assert spec.repo == "Qwen/Qwen-Image-2.1"
    assert spec.display_name == "Qwen Image 2.1"
    assert spec.group_label == "Qwen Image"
    assert spec.family == "qwen21"
    assert spec.model_config_name == "qwen_image_21"
    assert spec.license == "Qwen Research"
    assert spec.gated is False
    assert spec.enabled is False  # disabled by default
    assert spec.default_width == 2048
    assert spec.default_height == 2048
    assert spec.default_steps == 40
    assert spec.default_guidance == 1.0
    assert spec.supports_guidance is True
    assert spec.supports_negative_prompt is True
    assert spec.supports_image_to_image is False  # unified instruction edit path, not legacy img2img
    assert spec.dimension_step == 32
    assert spec.min_dimension == 32

    # Unified instruction editing
    assert spec.edit is not None
    assert spec.edit.family == "qwen21"
    assert spec.edit.model_config_name == "qwen_image_21"
    assert spec.edit.shares_weights is True
    assert spec.edit.enabled_by_default is True
    assert edit_enabled(spec) is True

    # Adversarial: old qwen family must not be satisfied
    assert spec.family != "qwen"
    assert spec.model_config_name != "qwen_image"


def test_qwen_image_21_dimension_alignment_32():
    spec = BASE_SPECS_BY_KEY["qwen-image-2.1"]
    assert spec.dimension_step == 32

    # 1000 // 32 * 32 == 992
    w, h = parse_size("1000x1000", step=spec.dimension_step)
    assert (w, h) == (992, 992)

    # 2048 is already a multiple of 32
    w, h = parse_size("2048x2048", step=spec.dimension_step)
    assert (w, h) == (2048, 2048)

    admission = Admission.__new__(Admission)
    admission.settings = Settings()
    w, h = admission.resolve_size(spec, "1000x1000")
    assert (w, h) == (992, 992)

    # Below 32 pixels must be rejected
    with pytest.raises(APIError) as exc_info:
        admission.resolve_size(spec, "24x24")
    assert "Dimension too small" in str(exc_info.value) or "requires" in str(exc_info.value)


def test_qds_registry_import_is_lightweight():
    """Importing qds.registry must not load torch, diffusers, mlx, mflux, or transformers."""
    probe = (
        "import sys\n"
        "import qds.registry\n"
        "forbidden = ('mflux', 'torch', 'diffusers', 'mlx', 'transformers')\n"
        "heavy = sorted(m for m in forbidden if m in sys.modules)\n"
        "print('HEAVY:', heavy)\n"
    )
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "HEAVY: []" in result.stdout, f"Found heavy imports: {result.stdout}"


def test_qwen21_processor_backend_is_a_runtime_dependency():
    """The published processor is unreachable without torchvision.

    Qwen Image 2.1 conditions on a Qwen3-VL VLM, and every path into its
    preprocessing imports torchvision at module scope: `AutoProcessor` builds
    the video branch, and the slow image processor imports
    `torchvision.transforms.v2` directly. torchvision used to be a dev-only
    dependency, so the packaged app resolved without it and the download
    failed at tokenizer load with "found ... but failed to load them".

    A subprocess, not `import torchvision`: this must fail when torchvision is
    missing from the *installed* runtime, which is exactly the shape of the
    original defect.
    """
    probe = (
        "from transformers.models.qwen2_vl.image_processing_qwen2_vl import "
        "Qwen2VLImageProcessor\n"
        "from transformers import Qwen3VLProcessor\n"
        "print('PROCESSOR_BACKEND_OK')\n"
    )
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "PROCESSOR_BACKEND_OK" in result.stdout


def test_qwen21_component_and_quantization_dispatch():
    from qds import components

    assert components.is_supported("qwen21") is True
    comp_specs = components.components_for("qwen21")
    comp_dict = {c.key: c for c in comp_specs}

    assert "transformer" in comp_dict
    assert "text_encoder" in comp_dict
    assert "vae" in comp_dict

    assert comp_dict["transformer"].quantized is True
    assert comp_dict["text_encoder"].quantized is True
    assert comp_dict["vae"].quantized is True

    capability = capability_for("qwen21")
    assert capability.supports_quantization is True
    assert capability.supports_prequantize is True
