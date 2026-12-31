# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Transformers reference of MiniCPM-o for genai_cli/test_inference.py, see image_text_to_text.py.

The model has no ``AutoModelForImageTextToText`` class: the image features are merged into the input embeddings by the
model code and the language model generates from them.

Usage: python minicpmo.py <model_dir> <image> <prompt> <max_new_tokens> <output.json>
"""

import json
import sys

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor, GenerationConfig


def main(model_dir: str, image_path: str, prompt: str, max_new_tokens: str, output: str) -> None:
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, torch_dtype=torch.float32).eval()
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    config = GenerationConfig(max_new_tokens=int(max_new_tokens), do_sample=False, pad_token_id=0)
    model.llm.generation_config.eos_token_id = None
    results = {}
    for name, content, images in (
        ("text", prompt, None),
        ("image", "<image>./</image>\n" + prompt, [Image.open(image_path).convert("RGB")]),
    ):
        text = processor.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        inputs = processor([text], images, return_tensors="pt")
        with torch.no_grad():
            if images is None:
                embeds = model.llm.get_input_embeddings()(inputs["input_ids"])
            else:
                embeds, _ = model.get_vllm_embedding(dict(inputs))
            outputs = model.llm.generate(
                inputs_embeds=embeds,
                attention_mask=torch.ones_like(inputs["input_ids"]),
                generation_config=config,
                output_logits=True,
                return_dict_in_generate=True,
            )
        tokens = outputs.sequences[0]
        log_prob = sum(torch.log_softmax(logits[0], -1)[token].item() for logits, token in zip(outputs.logits, tokens))
        results[name] = {"tokens": tokens.tolist(), "log_prob": log_prob}
    with open(output, "w", encoding="utf-8") as file:
        json.dump(results, file)


if __name__ == "__main__":
    main(*sys.argv[1:])
