"""FlowMatchEulerDiscreteScheduler for Qwen Image 2.1.

Exact parity with Diffusers FlowMatchEulerDiscreteScheduler with dynamic shifting
and shift_terminal=0.02.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from qds.qwen21.config import (
    BASE_IMAGE_SEQ_LEN,
    BASE_SHIFT,
    MAX_IMAGE_SEQ_LEN,
    MAX_SHIFT,
    NUM_TRAIN_TIMESTEPS,
    SHIFT_TERMINAL,
)

SCHEDULER_PATH = "qds.qwen21.scheduler.Qwen21FlowMatchScheduler"


def calculate_shift(
    image_seq_len: int,
    base_seq_len: int = BASE_IMAGE_SEQ_LEN,
    max_seq_len: int = MAX_IMAGE_SEQ_LEN,
    base_shift: float = BASE_SHIFT,
    max_shift: float = MAX_SHIFT,
) -> float:
    """Resolution-dependent shift multiplier mu used by Qwen-Image 2.1."""
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return float(image_seq_len * m + b)


class Qwen21FlowMatchScheduler:
    def __init__(
        self,
        num_inference_steps: int = 40,
        image_seq_len: int = 16384,
        num_train_timesteps: int = NUM_TRAIN_TIMESTEPS,
        shift_terminal: float = SHIFT_TERMINAL,
    ):
        self.num_inference_steps = num_inference_steps
        self.image_seq_len = image_seq_len
        self.num_train_timesteps = num_train_timesteps
        self.shift_terminal = shift_terminal

        self._sigmas, self._timesteps = self._compute_timesteps_and_sigmas()
        self._step_index = 0

    @property
    def sigmas(self) -> np.ndarray:
        return self._sigmas

    @property
    def timesteps(self) -> np.ndarray:
        return self._timesteps

    def _compute_timesteps_and_sigmas(self) -> tuple[np.ndarray, np.ndarray]:
        # 1. Base linear sigmas
        sigmas = np.linspace(1.0, 1.0 / self.num_inference_steps, self.num_inference_steps, dtype=np.float32)

        # 2. Dynamic exponential time shift
        mu = calculate_shift(self.image_seq_len)
        # exponential shift: exp(mu) / (exp(mu) + (1/t - 1))
        exp_mu = np.exp(mu)
        sigmas = exp_mu / (exp_mu + (1.0 / sigmas - 1.0))

        # 3. Stretch shift to terminal (0.02)
        if self.shift_terminal:
            one_minus_z = 1.0 - sigmas
            scale_factor = one_minus_z[-1] / (1.0 - self.shift_terminal)
            sigmas = 1.0 - (one_minus_z / scale_factor)

        timesteps = sigmas * self.num_train_timesteps

        # 4. Append terminal sigma 0.0
        full_sigmas = np.concatenate([sigmas, np.zeros(1, dtype=np.float32)])
        return full_sigmas, timesteps

    def step(self, noise: mx.array, timestep_idx: int, latents: mx.array) -> mx.array:
        """Single Euler integration step."""
        sigma = float(self._sigmas[timestep_idx])
        sigma_next = float(self._sigmas[timestep_idx + 1])
        dt = sigma_next - sigma
        return latents + noise * dt
