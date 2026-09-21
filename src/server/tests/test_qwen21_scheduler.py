"""Scheduler parity test for Qwen Image 2.1 against Diffusers FlowMatchEulerDiscreteScheduler."""

from __future__ import annotations

import numpy as np
import pytest

from qds.qwen21.scheduler import Qwen21FlowMatchScheduler, calculate_shift


@pytest.mark.parametrize("num_steps", (10, 20, 40, 50))
@pytest.mark.parametrize("resolution", (1024, 2048))
def test_qwen21_scheduler_full_array_parity_with_diffusers(num_steps, resolution):
    """Assert element-by-element exact parity against Diffusers."""
    from diffusers import FlowMatchEulerDiscreteScheduler as DiffusersScheduler

    # 1. Diffusers reference
    ref_scheduler = DiffusersScheduler(
        base_image_seq_len=256,
        base_shift=0.5,
        max_image_seq_len=8192,
        max_shift=0.9,
        num_train_timesteps=1000,
        shift=1.0,
        shift_terminal=0.02,
        time_shift_type="exponential",
        use_dynamic_shifting=True,
    )

    latent_tokens = (resolution // 16) * (resolution // 16)
    ref_mu = calculate_shift(
        latent_tokens,
        ref_scheduler.config.get("base_image_seq_len", 256),
        ref_scheduler.config.get("max_image_seq_len", 4096),
        ref_scheduler.config.get("base_shift", 0.5),
        ref_scheduler.config.get("max_shift", 1.15),
    )
    ref_sigmas = np.linspace(1.0, 1.0 / num_steps, num_steps)
    ref_scheduler.set_timesteps(num_inference_steps=num_steps, sigmas=ref_sigmas, mu=ref_mu)

    # 2. Ours
    ours = Qwen21FlowMatchScheduler(num_inference_steps=num_steps, image_seq_len=latent_tokens)

    np.testing.assert_allclose(
        ours.sigmas,
        ref_scheduler.sigmas.numpy(),
        rtol=1e-5,
        atol=1e-6,
        err_msg=f"Sigmas mismatch for {num_steps} steps, res {resolution}",
    )
    np.testing.assert_allclose(
        ours.timesteps,
        ref_scheduler.timesteps.numpy(),
        rtol=1e-5,
        atol=1e-4,
        err_msg=f"Timesteps mismatch for {num_steps} steps, res {resolution}",
    )
