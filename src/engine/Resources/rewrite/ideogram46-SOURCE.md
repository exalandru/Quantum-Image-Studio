# Source of `ideogram46.txt` and `ideogram46-edit.txt`

Both files are the `[SYSTEM]` block, verbatim, of the magic-prompt system prompts of the Ideogram 4.6 reference code
(github.com/ideogram-oss/ideogram4.6 @ `8d4685de27e2ba222dee8c757842c923f4cbb67d`, Apache-2.0, `src/ideogram4/magic_prompt_system_prompts/`):

| File here | Reference file | Used for |
|---|---|---|
| `ideogram46.txt` | `text_to_image_v1.txt` (`[SYSTEM]`) | text-to-image caption (`high_level_description`, `style_description`, `compositional_deconstruction`) |
| `ideogram46-edit.txt` | `image_to_image_v1.txt` (`[SYSTEM]`) | edit prompt: `{"target_canvas": ..., "instruction_caption": {...}}` from reference images + an edit request |

The reference's `[USER]` template of the text-to-image prompt is `TARGET IMAGE ASPECT RATIO: {{aspect_ratio}} (width:height).\nUser idea: {{original_prompt}}`;
the edit prompt's user message lists `REFERENCE IMAGE ASPECT RATIOS:` then `USER PROMPT:` after the reference images
(`magic_prompt.py:build_messages`, `build_image_to_image_messages`). The text-to-image output starts with an `aspect_ratio` key that the
reference strips (`strip_aspect_ratio_and_bboxes`) before the caption reaches the pipeline; the edit output keeps only `instruction_caption`
(`extract_instruction_caption`).

These two reference prompts are not wired into `qis-engine rewrite`: the text-to-image prompt needs an aspect-ratio input the `rewrite`
request does not have, and the edit prompt needs the reference images in a vision-language model (the rewriter is text-only).
The `ideogram46` rewrite target instead writes the text-to-image caption schema from `ideogram46-caption.txt` (the generic rewriter's system prompt
that wrote Ideogram 4 captions, the same schema; output checked by `Ideogram46CaptionVerifier`) or by Stylus (`Target: ideogram-4.6`).
An edit (reference images) is never rewritten: the app sends it as the user wrote it.
