# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native export of the image-text-to-text part of MiniCPM-o models (openbmb/MiniCPM-o-4_5).

The model is split into the four OpenVINO models consumed by ov::genai::VLMPipeline, with the inputs and outputs of
the optimum-intel export:

* ``openvino_text_embeddings_model``: ``input_ids`` -> ``inputs_embeds``.
* ``openvino_vision_embeddings_model``: ``pixel_values`` [batch, 3, patch_size, width],
  ``patch_attention_mask`` [batch, 1, patches] and ``position_ids`` [batch, patches] -> ``last_hidden_state``.
* ``openvino_resampler_model``: ``image_feature`` [batch, patches, hidden], ``pos_embed`` [patches, batch, hidden] and
  ``key_padding_mask`` [batch, patches] -> ``last_hidden_state`` [batch, queries, hidden].
* ``openvino_language_model``: the stateful decoder taking ``inputs_embeds``, ``attention_mask``, ``position_ids`` and
  ``beam_idx``.

Audio input and speech output are not exported: no OpenVINO GenAI pipeline consumes them for MiniCPM-o.
"""

import gc
import logging
import tempfile
from pathlib import Path

import openvino as ov

from openvino_genai._cli.exporters.base import NativeExporter, register_exporter
from openvino_genai._cli.exporters.common import (
    INT8_SYM_CONFIG,
    add_decoder_runtime_options,
    convert_exported_program,
    convert_tokenizer,
    copy_model_files,
    make_stateful,
    resolve_compression,
    resolve_model_dir,
    save_submodel,
    torch_export,
    weight_compression_config_from_args,
)

logger = logging.getLogger(__name__)

# Checkpoint files needed for the export. The assets directory of the repository (speech synthesis) is not used.
_ALLOW_PATTERNS = ["*.json", "*.safetensors", "pytorch_model*.bin", "*.py", "*.jinja", "*.txt"]


@register_exporter
class MiniCPMOExporter(NativeExporter):
    MODEL_TYPE = "minicpmo"
    TASKS = ("image-text-to-text",)
    TRANSFORMERS_VERSION = "4.51.0"
    REQUIRES_REMOTE_CODE = True

    def export(self) -> None:
        import torch
        from torch.export import Dim
        from transformers import AutoModel

        from openvino_genai._cli.exporters.minicpmo.modeling import (
            LanguageModel,
            Resampler,
            TextEmbeddings,
            VisionEmbeddings,
        )

        args = self.args
        model_dir = resolve_model_dir(args.model, args.cache_dir, _ALLOW_PATTERNS)
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)

        logger.info(f"Loading {args.model}")
        # The audio encoder and the speech decoder are not exported, so they are not even instantiated.
        model = AutoModel.from_pretrained(
            model_dir,
            trust_remote_code=True,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            variant=args.variant,
            init_audio=False,
            init_tts=False,
        )
        model.eval()
        llm_config = model.llm.config
        if llm_config.rope_scaling is not None or getattr(llm_config, "use_sliding_window", False):
            raise ValueError("RoPE scaling and sliding window attention are not supported by the MiniCPM-o exporter.")
        dynamic = Dim.DYNAMIC

        compression = weight_compression_config_from_args(args)
        # As in optimum-intel, the requested compression applies to the language model, the other (small) models get
        # int8_sym weights.
        other_compression = INT8_SYM_CONFIG if compression is not None else None

        def export_submodel(name, module, inputs, output_name):
            # ``inputs``: name -> (example tensor, dynamic dimensions)
            logger.info(f"Exporting the {name} model")
            ep = torch_export(
                module,
                args=tuple(example for example, _ in inputs.values()),
                dynamic_shapes=tuple({dim: dynamic for dim in dims} for _, dims in inputs.values()),
            )
            save_submodel(
                convert_exported_program(ep, list(inputs), [output_name]),
                output / f"openvino_{name}_model.xml",
                args.weight_format,
                other_compression,
            )

        batch, num_patches = 2, 6
        vision_config = model.config.vision_config
        patch_size = vision_config.patch_size
        export_submodel(
            "text_embeddings",
            TextEmbeddings(model.llm.model.embed_tokens),
            {"input_ids": (torch.randint(0, 100, (batch, 5)), (0, 1))},
            "inputs_embeds",
        )
        export_submodel(
            "vision_embeddings",
            VisionEmbeddings(model.vpm),
            {
                "pixel_values": (torch.rand(batch, 3, patch_size, patch_size * num_patches), (0, 3)),
                "patch_attention_mask": (torch.ones(batch, 1, num_patches), (0, 2)),
                "position_ids": (torch.arange(num_patches).repeat(batch, 1), (0, 1)),
            },
            "last_hidden_state",
        )
        export_submodel(
            "resampler",
            Resampler(model.resampler),
            {
                "image_feature": (torch.rand(batch, num_patches, vision_config.hidden_size), (0, 1)),
                "pos_embed": (torch.rand(num_patches, batch, llm_config.hidden_size), (0, 1)),
                "key_padding_mask": (torch.zeros(batch, num_patches), (0, 1)),
            },
            "last_hidden_state",
        )

        logger.info("Exporting the language model")
        language = LanguageModel(model.llm)
        seq_len, past_len = 5, 3
        num_layers = llm_config.num_hidden_layers
        kv_shape = (batch, llm_config.num_key_value_heads, past_len, language.head_dim)
        past_key_values = [torch.rand(kv_shape) for _ in range(2 * num_layers)]
        ep = torch_export(
            language,
            args=(
                torch.rand(batch, seq_len, llm_config.hidden_size),
                torch.ones(batch, past_len + seq_len, dtype=torch.int64),
                torch.arange(past_len, past_len + seq_len).repeat(batch, 1),
                past_key_values,
            ),
            dynamic_shapes={
                "inputs_embeds": {0: dynamic, 1: dynamic},
                "attention_mask": {0: dynamic, 1: dynamic},
                "position_ids": {0: dynamic, 1: dynamic},
                "past_key_values": [{0: dynamic, 2: dynamic}] * len(past_key_values),
            },
        )
        kv_names = [f"{layer}.{part}" for layer in range(num_layers) for part in ("key", "value")]
        language_model = convert_exported_program(
            ep,
            ["inputs_embeds", "attention_mask", "position_ids"] + [f"past_key_values.{name}" for name in kv_names],
            ["logits"] + [f"present.{name}" for name in kv_names],
        )
        make_stateful(language_model)
        del ep, language, model
        gc.collect()

        # The converted floating-point model is saved and read back before compression, so its weights are
        # memory-mapped from disk instead of staying in process memory next to the compressed weights.
        lm_path = output / "openvino_language_model.xml"
        language_compression = resolve_compression(language_model, args.weight_format, compression)
        add_decoder_runtime_options(language_model, compressed=language_compression is not None)
        if language_compression is None:
            save_submodel(language_model, lm_path, args.weight_format, None)
            del language_model
        else:
            with tempfile.TemporaryDirectory(dir=output, prefix=".genai_cli_") as tmp_dir:
                tmp_path = Path(tmp_dir) / lm_path.name
                ov.save_model(language_model, tmp_path, compress_to_fp16=False)
                del language_model
                gc.collect()
                save_submodel(ov.Core().read_model(tmp_path), lm_path, args.weight_format, language_compression)
        gc.collect()

        copy_model_files(model_dir, output)
        if not args.disable_convert_tokenizer:
            convert_tokenizer(model_dir, output, trust_remote_code=True)
        logger.info(f"Model exported to {output}")
