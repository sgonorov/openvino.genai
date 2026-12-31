# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native export of MiniCPM-o 4.5 (openbmb/MiniCPM-o-4_5): text, image and audio input, text and speech output.

The IRs are the ones ov::genai::VLMPipeline and ov::genai::OmniPipeline load, with the names, inputs and outputs of an
optimum-intel export:

* ``openvino_text_embeddings_model``: ``input`` -> ``inputs_embeds``, as the two TTS embedding models.
* ``openvino_vision_embeddings_model`` and ``openvino_resampler_model``: the NaViT SigLIP tower and the perceiver.
* ``openvino_audio_encoder_model``: ``input_features``, ``audio_feature_lens`` -> ``last_hidden_state``.
* ``openvino_language_model``: the stateful Qwen3 decoder, which returns ``logits`` and ``hidden_states``.
* speech output, a separate TTS model and its token2wav vocoder: ``openvino_tts_model`` (stateful),
  ``openvino_tts_text_embeddings_model``, ``openvino_tts_audio_embeddings_model``, ``openvino_tts_projector_model``,
  ``openvino_speech_code_encoder_model``, ``openvino_speaker_encoder_model``, ``openvino_flow_encoder_model``,
  ``openvino_flow_estimator_model`` and ``openvino_hift_model``, plus the default voice ``system_ref_audio.wav``.

The vocoder modules come from the ``stepaudio2`` package of ``minicpmo-utils``.
"""

import gc
import logging
import shutil
import tempfile
from pathlib import Path

import openvino as ov

from openvino_genai._cli.exporters.base import NativeExporter, register_exporter
from openvino_genai._cli.exporters.common import (
    INT8_SYM_CONFIG,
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

_DEFAULT_VOICE = "system_ref_audio.wav"
# The token2wav vocoder and the default voice live in the assets directory next to the checkpoint.
_ALLOW_PATTERNS = [
    "*.json",
    "*.safetensors",
    "pytorch_model*.bin",
    "*.py",
    "*.txt",
    "assets/token2wav/*",
    f"assets/{_DEFAULT_VOICE}",
]
_SPEECH_VERSION = "4.5"
# Default of `stepaudio2.Token2wav`.
_FLOW_TIMESTEPS = 10


def _checkpoint_dtype(model_dir: Path) -> str | None:
    """The safetensors dtype (e.g. ``BF16``) of the language model weights."""
    from safetensors import safe_open

    for path in sorted(model_dir.glob("*.safetensors")):
        with safe_open(path, framework="pt") as weights:
            for name in weights.keys():  # noqa: SIM118 (safe_open is not iterable)
                if name.startswith("llm."):
                    return weights.get_slice(name).get_dtype()
    return None


def _load_vocoder(asset_dir: Path):
    """The flow matching model and the HiFT generator of token2wav, which are not part of the transformers model."""
    import torch
    from hyperpyyaml import load_hyperpyyaml
    from stepaudio2.flashcosyvoice.modules.hifigan import HiFTGenerator
    from stepaudio2.token2wav import _setup_cosyvoice2_alias

    vocoder_dir = asset_dir / "token2wav"
    _setup_cosyvoice2_alias()
    with open(vocoder_dir / "flow.yaml", encoding="utf-8") as stream:
        flow = load_hyperpyyaml(stream)["flow"]
    flow.load_state_dict(torch.load(vocoder_dir / "flow.pt", map_location="cpu", weights_only=True))
    hift = HiFTGenerator()
    state_dict = torch.load(vocoder_dir / "hift.pt", map_location="cpu", weights_only=True)
    hift.load_state_dict({name.replace("generator.", ""): value for name, value in state_dict.items()})
    return flow.float().eval(), hift.float().eval()


def _speech_config(flow, hift, tokenizer) -> dict:
    """What OpenVINO GenAI needs to run the TTS and the vocoder, saved in config.json."""
    return {
        "vocab_size": flow.input_embedding.num_embeddings,
        "spk_embed_dim": flow.spk_embed_affine_layer.in_features,
        "num_mels": flow.output_size,
        "up_rate": flow.up_rate,
        "cfg_rate": flow.decoder.inference_cfg_rate,
        "n_timesteps": _FLOW_TIMESTEPS,
        "n_fft": hift.istft_params["n_fft"],
        "hop_length": hift.istft_params["hop_len"],
        "sampling_rate": hift.sampling_rate,
        "audio_limit": hift.audio_limit,
        "tts_bos_token_id": tokenizer.convert_tokens_to_ids("<|tts_bos|>"),
        "tts_eos_token_id": tokenizer.convert_tokens_to_ids("<|tts_eos|>"),
    }


def _model_path(output: Path, name: str) -> Path:
    return output / f"openvino_{name}_model.xml"


def _export(module, inputs: dict, dynamic_dims: dict[str, tuple[int, ...]], outputs: list[str]) -> ov.Model:
    """Converts ``module``, whose forward takes ``inputs``; ``dynamic_dims`` lists the dynamic axes of every input."""
    from torch.export import Dim

    module.eval()
    ep = torch_export(
        module,
        kwargs=inputs,
        dynamic_shapes={name: {axis: Dim.DYNAMIC for axis in dynamic_dims[name]} for name in inputs},
    )
    return convert_exported_program(ep, list(inputs), outputs)


def _export_embeddings(embedding) -> ov.Model:
    """Converts a token embedding, whose input optimum-intel names ``input``."""
    import torch

    from openvino_genai._cli.exporters.minicpmo import modeling

    ov_model = _export(
        modeling.Embeddings(embedding),
        {"input_ids": torch.randint(0, 100, (2, 5))},
        {"input_ids": (0, 1)},
        ["inputs_embeds"],
    )
    ov_model.input(0).get_tensor().set_names({"input"})
    ov_model.validate_nodes_and_infer_types()
    return ov_model


def _export_decoder(decoder, config, hidden_size: int, outputs: list[str]) -> ov.Model:
    """Converts a ``DecoderLM`` and turns its key / value cache into states."""
    import torch
    from torch.export import Dim

    batch, seq_len, past_len = 2, 5, 3
    kv_shape = (batch, decoder.num_key_value_heads, past_len, decoder.head_dim)
    past_key_values = [torch.rand(kv_shape) for _ in range(2 * config.num_hidden_layers)]
    dynamic = Dim.DYNAMIC
    decoder.eval()
    ep = torch_export(
        decoder,
        args=(
            torch.rand(batch, seq_len, hidden_size),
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
    names = [f"{layer}.{part}" for layer in range(config.num_hidden_layers) for part in ("key", "value")]
    model = convert_exported_program(
        ep,
        ["inputs_embeds", "attention_mask", "position_ids"] + [f"past_key_values.{name}" for name in names],
        outputs + [f"present.{name}" for name in names],
    )
    make_stateful(model)
    return model


@register_exporter
class MiniCPMOExporter(NativeExporter):
    MODEL_TYPE = "minicpmo"
    # The task optimum-intel exports the model with, there is no `any-to-any` export task.
    TASKS = ("image-text-to-text",)
    # The version of the model card, its remote code does not work with 4.52 and newer.
    TRANSFORMERS_VERSION = "4.51.0"
    # stepaudio2, the vocoder of the speech output.
    EXTRA_REQUIREMENTS = ("minicpmo-utils[all]==1.0.6",)
    REQUIRES_REMOTE_CODE = True

    @classmethod
    def supports(cls, config: dict) -> bool:
        # Older generations have other speech modules and are exported through optimum-intel.
        return str(config.get("version", "")) == _SPEECH_VERSION

    def export(self) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        from openvino_genai._cli.exporters.minicpmo import modeling

        args = self.args
        model_dir = resolve_model_dir(args.model, args.cache_dir, _ALLOW_PATTERNS)
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)

        # The weights stay in the precision of the checkpoint (bf16), which the large language model needs to fit in
        # memory. Smaller submodels are converted to fp32 one by one.
        if args.weight_format == "fp16":
            dtype = torch.float16
        else:
            dtype = torch.bfloat16 if _checkpoint_dtype(model_dir) == "BF16" else torch.float32
        logger.info(f"Loading {args.model}")
        model = AutoModel.from_pretrained(
            model_dir,
            trust_remote_code=True,
            torch_dtype=dtype,
            attn_implementation="sdpa",
            variant=args.variant,
        )
        model.eval().requires_grad_(False)
        config = model.config
        has_audio_input = bool(config.init_audio)
        has_speech_output = bool(config.init_tts)

        compression = weight_compression_config_from_args(args)
        # The requested compression applies to the language model, the other models get int8_sym weights.
        other_compression = INT8_SYM_CONFIG if compression is not None else None

        def save(ov_model: ov.Model, name: str) -> None:
            save_submodel(ov_model, _model_path(output, name), args.weight_format, other_compression)

        logger.info("Exporting the text embeddings model")
        save(_export_embeddings(model.llm.model.embed_tokens.float()), "text_embeddings")

        logger.info("Exporting the vision embeddings and resampler models")
        vpm = model.vpm.float()
        patch_size = vpm.config.patch_size
        save(
            _export(
                modeling.VisionEmbeddings(vpm),
                {
                    "pixel_values": torch.rand(2, 3, patch_size, 6 * patch_size),
                    "patch_attention_mask": torch.ones(2, 1, 6),
                    "position_ids": torch.zeros(2, 6, dtype=torch.int64),
                },
                {"pixel_values": (0, 2, 3), "patch_attention_mask": (0, 2), "position_ids": (0, 1)},
                ["last_hidden_state"],
            ),
            "vision_embeddings",
        )
        save(
            _export(
                modeling.Resampler(model.resampler.float()),
                {
                    "image_feature": torch.rand(2, 6, vpm.config.hidden_size),
                    "pos_embed": torch.rand(6, 2, config.hidden_size),
                    "key_padding_mask": torch.zeros(2, 6),
                },
                {"image_feature": (0, 1), "pos_embed": (0, 1), "key_padding_mask": (0, 1)},
                ["last_hidden_state"],
            ),
            "resampler",
        )

        if has_audio_input:
            logger.info("Exporting the audio encoder model")
            model.apm.float()
            model.audio_projection_layer.float()
            save(
                _export(
                    modeling.AudioEncoder(model),
                    {
                        "input_features": torch.rand(2, model.apm.config.num_mel_bins, 200),
                        "audio_feature_lens": torch.tensor([200, 150]),
                    },
                    {"input_features": (0, 2), "audio_feature_lens": (0,)},
                    ["last_hidden_state"],
                ),
                "audio_encoder",
            )

        if has_speech_output:
            tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
            config.speech_config = self._export_speech_output(model, tokenizer, model_dir, output, save)

        logger.info("Exporting the language model")
        language_model = _export_decoder(
            modeling.DecoderLM(
                model.llm.model, model.llm.lm_head.weight, config, return_hidden_states=has_speech_output
            ),
            config,
            config.hidden_size,
            ["logits", "hidden_states"] if has_speech_output else ["logits"],
        )
        # GPU: keeps the fp16 activations in range, as in the optimum-intel export.
        language_model.set_rt_info(8.0, ["runtime_options", "ACTIVATIONS_SCALE_FACTOR"])

        copy_model_files(model_dir, output)
        config.save_pretrained(output)
        model.generation_config.save_pretrained(output)

        # The language model is compressed in a second pass: the converted model is saved and read back, so its weights
        # are memory-mapped from disk instead of staying in process memory next to the compressed weights.
        lm_path = _model_path(output, "language")
        language_compression = resolve_compression(language_model, args.weight_format, compression)
        # The converted constants may share the memory of the torch weights (seen with bf16, where saving after the
        # torch model was freed segfaults): `model` is released only once the converted model is on disk.
        if language_compression is None:
            save_submodel(language_model, lm_path, args.weight_format, None)
            del language_model, model
        else:
            with tempfile.TemporaryDirectory(dir=output, prefix=".genai_cli_") as tmp_dir:
                tmp_path = Path(tmp_dir) / lm_path.name
                ov.save_model(language_model, tmp_path, compress_to_fp16=False)
                del language_model, model
                gc.collect()
                save_submodel(ov.Core().read_model(tmp_path), lm_path, args.weight_format, language_compression)
        gc.collect()

        if not args.disable_convert_tokenizer:
            convert_tokenizer(model_dir, output, trust_remote_code=True)
        logger.info(f"Model exported to {output}")

    def _export_speech_output(self, model, tokenizer, model_dir: Path, output: Path, save) -> dict:
        """Exports the TTS and the vocoder, returns the `speech_config` of config.json."""
        import torch

        from openvino_genai._cli.exporters.minicpmo import modeling

        tts = model.tts.float()
        tts_config = self._tts_decoder_config(model.config.tts_config)

        logger.info("Exporting the TTS models")
        for name, embedding in (("tts_text_embeddings", tts.emb_text), ("tts_audio_embeddings", tts.emb_code[0])):
            save(_export_embeddings(embedding), name)
        save(
            _export(
                modeling.TTSProjector(tts),
                {"hidden_states": torch.rand(2, 5, model.config.hidden_size)},
                {"hidden_states": (0, 1)},
                ["last_hidden_state"],
            ),
            "tts_projector",
        )
        # The audio code head is weight normalized: the identity input gives its effective weight.
        head = tts.head_code[0]
        head_weight = torch.nn.Parameter(head(torch.eye(tts_config.hidden_size)).T.contiguous(), requires_grad=False)
        save(
            _export_decoder(
                modeling.DecoderLM(tts.model, head_weight, tts_config, return_hidden_states=False),
                tts_config,
                tts_config.hidden_size,
                ["logits"],
            ),
            "tts",
        )

        logger.info("Exporting the vocoder models")
        asset_dir = model_dir / "assets"
        # These networks pick codebook entries, describe the voice and integrate the pitch over the whole reply:
        # fp16 or int8 weights change the result, so they keep fp32 weights.
        for name, file_name in (
            ("speech_code_encoder", "speech_tokenizer_v2_25hz.onnx"),
            ("speaker_encoder", "campplus.onnx"),
        ):
            ov.save_model(
                ov.convert_model(asset_dir / "token2wav" / file_name),
                _model_path(output, name),
                compress_to_fp16=False,
            )
        if (asset_dir / _DEFAULT_VOICE).is_file():
            shutil.copyfile(asset_dir / _DEFAULT_VOICE, output / _DEFAULT_VOICE)

        flow, hift = _load_vocoder(asset_dir)
        # Read before modeling.HiFT, which changes the clipping of the vocoder it wraps.
        speech_config = _speech_config(flow, hift, tokenizer)
        num_mels = flow.output_size
        save(
            _export(
                modeling.FlowEncoder(flow),
                {
                    "token": torch.randint(0, flow.input_embedding.num_embeddings, (2, 11)),
                    "embedding": torch.rand(2, flow.spk_embed_affine_layer.in_features),
                },
                {"token": (0, 1), "embedding": (0,)},
                ["hidden_states", "spks"],
            ),
            "flow_encoder",
        )
        frames = 22
        save(
            _export(
                flow.decoder.estimator,
                {
                    "x": torch.rand(2, num_mels, frames),
                    "mask": torch.ones(2, 1, frames),
                    "mu": torch.rand(2, num_mels, frames),
                    "t": torch.rand(2),
                    "spks": torch.rand(2, num_mels),
                    "cond": torch.rand(2, num_mels, frames),
                },
                {"x": (0, 2), "mask": (0, 2), "mu": (0, 2), "t": (0,), "spks": (0,), "cond": (0, 2)},
                ["velocity"],
            ),
            "flow_estimator",
        )
        ov.save_model(
            _export(
                modeling.HiFT(hift),
                {"speech_feat": torch.rand(2, num_mels, frames)},
                {"speech_feat": (0, 2)},
                ["spectrum"],
            ),
            _model_path(output, "hift"),
            compress_to_fp16=False,
        )
        return speech_config

    @staticmethod
    def _tts_decoder_config(tts_config):
        from transformers import LlamaConfig

        names = (
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_hidden_layers",
            "num_key_value_heads",
            "max_position_embeddings",
        )
        return LlamaConfig(**{name: getattr(tts_config, name) for name in names})
