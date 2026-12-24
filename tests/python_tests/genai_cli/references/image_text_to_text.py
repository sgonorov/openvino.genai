# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Transformers reference for genai_cli/test_inference.py, run in a subprocess with the transformers version the model
is exported with.

Runs the image-text-to-text model on the prompt, without and with the image, and saves the greedily generated tokens
and the sum of their log-probabilities. The end of sequence token is disabled, so that max_new_tokens tokens are
compared.

Usage: python image_text_to_text.py <model_dir> <image> <prompt> <max_new_tokens> <output.json>
"""

import json
import sys

import torch
from PIL import Image
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForImageTextToText,
    AutoProcessor,
    GenerationConfig,
)


def _generate_minicpmo(model, processor, prompt: str, image, config: GenerationConfig):
    """MiniCPM-o has its own processor and embeds the images before calling the generation of its language model."""
    images = [] if image is None else [image.convert("RGB")]
    content = "<image>./</image>\n" * len(images) + prompt
    text = processor.tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )
    inputs = processor([text], [images], return_tensors="pt")
    with torch.no_grad():
        inputs_embeds, _ = model.get_vllm_embedding(inputs)
        outputs = model.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=torch.ones_like(inputs["input_ids"]),
            generation_config=config,
            output_logits=True,
            return_dict_in_generate=True,
        )
    # Without input ids, the sequences only hold the new tokens.
    return outputs.sequences[0], outputs.logits


def main(model_dir: str, image_path: str, prompt: str, max_new_tokens: str, output: str) -> None:
    is_minicpmo = AutoConfig.from_pretrained(model_dir, trust_remote_code=True).model_type == "minicpmo"
    if is_minicpmo:
        model = AutoModel.from_pretrained(
            model_dir, trust_remote_code=True, torch_dtype=torch.float32, init_audio=False, init_tts=False
        ).eval()
        generation_config = model.llm.generation_config
    else:
        model = AutoModelForImageTextToText.from_pretrained(model_dir, trust_remote_code=True, dtype=torch.float32)
        model.eval()
        generation_config = model.generation_config
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    # generate() takes the values left at their defaults in the passed config from the model generation config.
    generation_config.eos_token_id = None
    config = GenerationConfig(max_new_tokens=int(max_new_tokens), do_sample=False)
    results = {}
    for name, image in (("text", None), ("image", Image.open(image_path))):
        if is_minicpmo:
            tokens, logits = _generate_minicpmo(model, processor, prompt, image, config)
        else:
            content = [{"type": "text", "text": prompt}]
            if image is not None:
                content.insert(0, {"type": "image", "image": image})
            inputs = processor.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
            with torch.no_grad():
                outputs = model.generate(
                    **inputs, generation_config=config, output_logits=True, return_dict_in_generate=True
                )
            tokens, logits = outputs.sequences[0, inputs["input_ids"].shape[1] :], outputs.logits
        log_prob = sum(torch.log_softmax(step[0], -1)[token].item() for step, token in zip(logits, tokens))
        results[name] = {"tokens": tokens.tolist(), "log_prob": log_prob}
    with open(output, "w", encoding="utf-8") as file:
        json.dump(results, file)


if __name__ == "__main__":
    main(*sys.argv[1:])
