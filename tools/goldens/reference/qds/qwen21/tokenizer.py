"""Tokenization for Qwen Image 2.1 prompts."""

from __future__ import annotations

from typing import Any

import mlx.core as mx
from mflux.models.common.tokenizer import BaseTokenizer, TokenizerOutput

SYS_PROMPT = "Comprehend and analyze the provided prompt."
PROMPT_TEMPLATE_T2I = (
    f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
    f"<|im_start|>user\n{{}}<|im_end|>\n"
    f"<|im_start|>assistant\n"
)
PROMPT_TEMPLATE_TI2I = (
    f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
    f"<|im_start|>user\n<image1><|vision_start|><|image_pad|><|vision_end|>{{}}<|im_end|>\n"
    f"<|im_start|>assistant\n"
)


class Qwen21Tokenizer(BaseTokenizer):
    def __init__(self, tokenizer: Any, max_length: int = 1024):
        super().__init__(tokenizer, max_length)
        self.processor = getattr(tokenizer, "processor", tokenizer)
        self.raw_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)

    def __call__(self, *args, **kwargs):
        if callable(self.processor) and self.processor is not self:
            return self.processor(*args, **kwargs)
        if callable(self.raw_tokenizer) and self.raw_tokenizer is not self:
            return self.raw_tokenizer(*args, **kwargs)
        raise TypeError("Neither processor nor tokenizer is callable.")

    def tokenize(
        self,
        prompt: str | list[str],
        images: list[Any] | None = None,
        max_length: int | None = None,
        **kwargs,
    ) -> TokenizerOutput:
        max_length = max_length or self.max_length
        prompts = [prompt] if isinstance(prompt, str) else list(prompt)
        prompts = [" " if not p else p for p in prompts]

        if not images:
            formatted = [PROMPT_TEMPLATE_T2I.format(p) for p in prompts]
            proc_obj = self.raw_tokenizer if callable(self.raw_tokenizer) else self.processor
            encoded = proc_obj(
                formatted,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="np",
            )
            return TokenizerOutput(
                input_ids=mx.array(encoded["input_ids"]),
                attention_mask=mx.array(encoded["attention_mask"]),
                pixel_values=None,
                image_grid_thw=None,
            )

        # Multimodal branch
        n_imgs = len(images)
        replace = "<image1><|vision_start|><|image_pad|><|vision_end|>"
        for i in range(2, n_imgs + 1):
            replace += f" <image{i}><|vision_start|><|image_pad|><|vision_end|>"
        template = PROMPT_TEMPLATE_TI2I.replace(
            "<image1><|vision_start|><|image_pad|><|vision_end|>", replace
        )
        formatted = [template.format(p) for p in prompts]
        proc_obj = self.processor if callable(self.processor) else self.raw_tokenizer
        encoded = proc_obj(
            text=formatted,
            images=images,
            padding=True,
            return_tensors="np",
        )
        pixel_values = mx.array(encoded["pixel_values"]) if "pixel_values" in encoded else None
        image_grid_thw = mx.array(encoded["image_grid_thw"]) if "image_grid_thw" in encoded else None
        return TokenizerOutput(
            input_ids=mx.array(encoded["input_ids"]),
            attention_mask=mx.array(encoded["attention_mask"]),
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
        )
