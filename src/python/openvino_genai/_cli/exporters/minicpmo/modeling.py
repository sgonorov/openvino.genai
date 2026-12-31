# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Export wrappers of the MiniCPM-o submodels.

The wrappers run the weights of the loaded model but spell out the math themselves, so that the exported graphs have
static head dimensions, no data-dependent control flow and the attention forms OpenVINO recognises. Their inputs are
the ones OpenVINO GenAI feeds.

This module imports torch: import it only while exporting.
"""

import math
import types

import torch
import torch.nn.functional as F
from torch import nn


def _linear(layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """``layer(x)`` computed in the precision of ``x``. Weights stored in bf16 / fp16 become ``Constant -> Convert`` in
    the OpenVINO model, so large models are exported without an fp32 copy of their weights."""
    bias = None if layer.bias is None else layer.bias.to(x.dtype)
    return F.linear(x, layer.weight.to(x.dtype), bias)


def _rms_norm(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon)
    return norm.weight.to(x.dtype) * x


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class DecoderLM(nn.Module):
    """A Llama / Qwen3 decoder with flat past key / value inputs, to be made stateful after conversion.

    Returns ``logits``, the normalized last hidden state if ``return_hidden_states``, and the updated keys and values.
    """

    def __init__(self, model: nn.Module, head_weight: nn.Parameter, config, return_hidden_states: bool):
        super().__init__()
        self.layers = model.layers
        self.norm = model.norm
        self.head_weight = head_weight
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        self.return_hidden_states = return_hidden_states
        inv_freq = 1.0 / config.rope_theta ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _attention(self, attn, x, cos, sin, past_key, past_value, mask):
        batch, seq_len = x.shape[0], x.shape[1]
        query = _linear(attn.q_proj, x).view(batch, seq_len, self.num_heads, self.head_dim)
        key = _linear(attn.k_proj, x).view(batch, seq_len, self.num_key_value_heads, self.head_dim)
        value = _linear(attn.v_proj, x).view(batch, seq_len, self.num_key_value_heads, self.head_dim)
        # Qwen3 normalizes queries and keys, Llama does not.
        if hasattr(attn, "q_norm"):
            query, key = _rms_norm(attn.q_norm, query), _rms_norm(attn.k_norm, key)
        query, key, value = query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)

        query = query * cos + _rotate_half(query) * sin
        key = key * cos + _rotate_half(key) * sin
        key = torch.cat([past_key, key], dim=2)
        value = torch.cat([past_value, value], dim=2)

        keys, values = key, value
        repeats = self.num_heads // self.num_key_value_heads
        if repeats > 1:
            shape = (batch, self.num_key_value_heads, repeats, keys.shape[2], self.head_dim)
            flat = (batch, self.num_heads, keys.shape[2], self.head_dim)
            keys = keys[:, :, None].expand(shape).reshape(flat)
            values = values[:, :, None].expand(shape).reshape(flat)
        output = F.scaled_dot_product_attention(query, keys, values, attn_mask=mask)
        output = output.transpose(1, 2).reshape(batch, seq_len, self.num_heads * self.head_dim)
        return _linear(attn.o_proj, output), key, value

    def forward(self, inputs_embeds, attention_mask, position_ids, past_key_values):
        hidden_states = inputs_embeds
        seq_len = inputs_embeds.shape[1]
        past_len = past_key_values[0].shape[2]

        q_positions = torch.arange(seq_len, device=inputs_embeds.device) + past_len
        kv_positions = torch.arange(attention_mask.shape[1], device=inputs_embeds.device)
        allowed = (kv_positions[None, :] <= q_positions[:, None])[None] & attention_mask[:, None, :].bool()
        mask = torch.where(allowed[:, None], 0.0, torch.finfo(torch.float32).min)

        # MatMul broadcasts the batch: an explicit expand would take the batch size from a shape torch.export may
        # tie to attention_mask, which the PagedAttention transformation removes.
        freqs = (self.inv_freq[None, :, None] @ position_ids[:, None, :].float()).transpose(1, 2)
        angles = torch.cat((freqs, freqs), dim=-1)
        cos, sin = angles.cos().unsqueeze(1), angles.sin().unsqueeze(1)

        present = []
        for index, layer in enumerate(self.layers):
            attn_output, key, value = self._attention(
                layer.self_attn,
                _rms_norm(layer.input_layernorm, hidden_states),
                cos,
                sin,
                past_key_values[2 * index],
                past_key_values[2 * index + 1],
                mask,
            )
            present += [key, value]
            hidden_states = hidden_states + attn_output
            residual = hidden_states
            x = _rms_norm(layer.post_attention_layernorm, hidden_states)
            gate = F.silu(_linear(layer.mlp.gate_proj, x))
            hidden_states = residual + _linear(layer.mlp.down_proj, gate * _linear(layer.mlp.up_proj, x))

        hidden_states = _rms_norm(self.norm, hidden_states)
        logits = F.linear(hidden_states, self.head_weight.to(hidden_states.dtype))
        outputs = [logits, hidden_states] if self.return_hidden_states else [logits]
        return (*outputs, *present)


class Embeddings(nn.Module):
    def __init__(self, embedding: nn.Module):
        super().__init__()
        self.embedding = embedding

    def forward(self, input_ids):
        return self.embedding(input_ids)


class VisionEmbeddings(nn.Module):
    """The NaViT SigLIP tower. The position embedding indices of the patches are computed by the pipeline."""

    def __init__(self, vpm: nn.Module):
        super().__init__()
        self.vpm = vpm
        self.num_heads = vpm.config.num_attention_heads
        self.head_dim = vpm.config.hidden_size // vpm.config.num_attention_heads

    def forward(self, pixel_values, patch_attention_mask, position_ids):
        embeddings = self.vpm.embeddings
        hidden_states = embeddings.patch_embedding(pixel_values).flatten(2).transpose(1, 2)
        hidden_states = hidden_states + embeddings.position_embedding(position_ids)
        batch, num_patches, hidden_size = hidden_states.shape
        # Padding patches are not attended to.
        mask = torch.where(
            patch_attention_mask.view(batch, 1, 1, num_patches) > 0.5, 0.0, torch.finfo(hidden_states.dtype).min
        )
        for layer in self.vpm.encoder.layers:
            attn = layer.self_attn
            x = layer.layer_norm1(hidden_states)
            query, key, value = (
                proj(x).view(batch, num_patches, self.num_heads, self.head_dim).transpose(1, 2)
                for proj in (attn.q_proj, attn.k_proj, attn.v_proj)
            )
            output = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
            output = output.transpose(1, 2).reshape(batch, num_patches, hidden_size)
            hidden_states = hidden_states + attn.out_proj(output)
            hidden_states = hidden_states + layer.mlp(layer.layer_norm2(hidden_states))
        return self.vpm.post_layernorm(hidden_states)


class Resampler(nn.Module):
    """The cross attention of the resampler. The 2D position embeddings and the padding mask (0 or -inf) are built by
    the pipeline, with ``pos_embed`` in the [patches, batch, hidden] layout."""

    def __init__(self, resampler: nn.Module):
        super().__init__()
        self.resampler = resampler
        self.num_heads = resampler.attn.num_heads
        self.head_dim = resampler.attn.head_dim

    def forward(self, image_feature, pos_embed, key_padding_mask):
        resampler, attn = self.resampler, self.resampler.attn
        batch = image_feature.shape[0]
        features = resampler.ln_kv(resampler.kv_proj(image_feature))
        query = resampler.ln_q(resampler.query).unsqueeze(0).expand(batch, -1, -1)
        key = features + pos_embed.transpose(0, 1)

        weights = attn.in_proj_weight.chunk(3)
        biases = attn.in_proj_bias.chunk(3)
        query, key, value = (
            F.linear(x, weight, bias).view(batch, x.shape[1], self.num_heads, self.head_dim).transpose(1, 2)
            for x, weight, bias in zip((query, key, features), weights, biases)
        )
        output = F.scaled_dot_product_attention(query, key, value, attn_mask=key_padding_mask[:, None, None, :])
        output = output.transpose(1, 2).reshape(batch, resampler.num_queries, resampler.embed_dim)
        return resampler.ln_post(attn.out_proj(output)) @ resampler.proj


class AudioEncoder(nn.Module):
    """Speech encoder, projector and pooling, see ``MiniCPMO.get_audio_embedding`` of the model code."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.apm = model.apm
        self.projection = model.audio_projection_layer
        self.pool_step = model.config.audio_pool_step
        self.chunk_frames = int(model.config.audio_chunk_length * 50)
        self.num_heads = model.apm.config.encoder_attention_heads
        self.head_dim = model.apm.config.d_model // self.num_heads

    def forward(self, input_features, audio_feature_lens):
        apm = self.apm
        hidden_states = F.gelu(apm.conv1(input_features))
        hidden_states = F.gelu(apm.conv2(hidden_states)).transpose(1, 2)
        batch, seq_len, hidden_size = hidden_states.shape
        positions = torch.arange((input_features.shape[2] - 1) // 2 + 1)
        hidden_states = hidden_states + F.embedding(positions, apm.embed_positions.weight)

        # A frame attends to its chunk and the chunks before it, padding frames are masked.
        chunk_end = (positions // self.chunk_frames + 1) * self.chunk_frames
        masked = (positions[None, :] >= chunk_end[:, None])[None] | (positions[None, :] >= audio_feature_lens[:, None])[
            :, None, :
        ]
        mask = torch.where(masked[:, None], float("-inf"), 0.0)

        for layer in apm.layers:
            attn = layer.self_attn
            x = layer.self_attn_layer_norm(hidden_states)
            query, key, value = (
                proj(x).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
                for proj in (attn.q_proj, attn.k_proj, attn.v_proj)
            )
            output = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
            output = output.transpose(1, 2).reshape(batch, seq_len, hidden_size)
            hidden_states = hidden_states + attn.out_proj(output)
            x = layer.final_layer_norm(hidden_states)
            hidden_states = hidden_states + layer.fc2(F.gelu(layer.fc1(x)))

        embeds = self.projection(apm.layer_norm(hidden_states))
        return F.avg_pool1d(embeds.transpose(1, 2), self.pool_step, self.pool_step).transpose(1, 2)


class TTSProjector(nn.Module):
    """Projects the language model hidden states into the TTS embedding space."""

    def __init__(self, tts: nn.Module):
        super().__init__()
        self.projector = tts.projector_semantic
        self.normalize = tts.config.normalize_projected_hidden

    def forward(self, hidden_states):
        hidden_states = self.projector(hidden_states)
        if self.normalize:
            hidden_states = F.normalize(hidden_states, p=2.0, dim=-1)
        return hidden_states


class FlowEncoder(nn.Module):
    """Speech codes (of the reference voice and the generated ones) and the speaker embedding to the condition of the
    flow matching decoder."""

    def __init__(self, flow: nn.Module):
        super().__init__()
        self.flow = flow

    def forward(self, token, embedding):
        spks = self.flow.spk_embed_affine_layer(F.normalize(embedding, dim=1))
        token_len = torch.ones_like(token[:, 0]) * token.shape[1]
        hidden_states, _ = self.flow.encoder(self.flow.input_embedding(token.clamp(min=0)), token_len)
        return self.flow.encoder_proj(hidden_states), spks


def _f02sine(self, f0_values: torch.Tensor) -> torch.Tensor:
    """``SineGen2._f02sine`` of stepaudio2 for the sine (not pulse) source.

    The original downsamples with ``interpolate(scale_factor=1 / upsample_scale)``. OpenVINO computes that output
    size in fp32, which is one frame short for some lengths (e.g. 2090 or 3000 mel frames) and fails the inference.
    Linear downsampling by an even integer factor averages the two middle samples of every window, which is written
    with slices here and has the exact size.
    """
    rad_values = (f0_values / self.sampling_rate) % 1
    phase = torch.rand(f0_values.shape[0], f0_values.shape[2], device=f0_values.device)
    # No initial phase noise for the fundamental.
    phase = torch.cat([torch.zeros_like(phase[:, :1]), phase[:, 1:]], dim=1)
    # As in the original, which indexes dimension 1 (time): the noise goes to the first time step.
    rad_values = torch.cat([rad_values[:, :1] + phase[:, None, :], rad_values[:, 1:]], dim=1)

    middle = self.upsample_scale // 2
    rad_values = 0.5 * (rad_values[:, middle - 1 :: self.upsample_scale] + rad_values[:, middle :: self.upsample_scale])
    phase = torch.cumsum(rad_values, dim=1) * (2 * math.pi)
    phase = F.interpolate(phase.transpose(1, 2) * self.upsample_scale, scale_factor=self.upsample_scale, mode="linear")
    return torch.sin(phase.transpose(1, 2))


class HiFT(nn.Module):
    """HiFT up to the inverse STFT, which the pipeline computes: returns the magnitude and phase of the spectrum."""

    def __init__(self, hift: nn.Module):
        super().__init__()
        self.hift = hift
        # Reuse the forward of the vocoder, only the inverse STFT and the clipping after it are left out.
        hift._istft = lambda magnitude, phase: torch.cat([magnitude, phase], dim=1)
        hift.audio_limit = float("inf")
        sine_generator = hift.m_source.l_sin_gen
        sine_generator._f02sine = types.MethodType(_f02sine, sine_generator)

    def forward(self, speech_feat):
        return self.hift(speech_feat)[0]
