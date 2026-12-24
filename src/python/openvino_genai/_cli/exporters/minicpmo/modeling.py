# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Traceable forms of the MiniCPM-o submodels.

The modules reuse the weights of the loaded checkpoint. The math follows the model's remote code and the Qwen2 / Qwen3
decoders of transformers, written with static head counts and a direct scaled_dot_product_attention call, so the
OpenVINO plugins fuse the graphs. The data-dependent preparation (position ids, attention masks, resampler position
embeddings) runs in ov::genai (src/cpp/src/visual_language/minicpm/classes.cpp).
"""

import torch
import torch.nn.functional as F
from torch import nn

# Fill value of masked attention positions that stays finite in the f16 inference of the GPU plugin.
_MASKED = torch.finfo(torch.float16).min


def _split_linear(weight: torch.Tensor, bias: torch.Tensor | None, parts: int) -> list[nn.Linear]:
    """Splits a fused projection into ``parts`` linear layers. The weights are views, so no memory is copied."""
    size = weight.shape[0] // parts
    layers = []
    for part in range(parts):
        layer = nn.Linear(weight.shape[1], size, bias=bias is not None, device="meta")
        layer.weight = nn.Parameter(weight.detach()[part * size : (part + 1) * size], requires_grad=False)
        if bias is not None:
            layer.bias = nn.Parameter(bias.detach()[part * size : (part + 1) * size], requires_grad=False)
        layers.append(layer)
    return layers


def _rms_norm(x: torch.Tensor, norm: nn.Module) -> torch.Tensor:
    input_dtype = x.dtype
    x = x.to(torch.float32)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon)
    return norm.weight * x.to(input_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class TextEmbeddings(nn.Module):
    def __init__(self, embedding: nn.Module):
        super().__init__()
        self.embedding = embedding

    def forward(self, input_ids):
        return self.embedding(input_ids)


class VisionEmbeddings(nn.Module):
    """SigLIP vision tower over NaViT-packed images: one row of ``patch_size`` high patches per image or slice."""

    def __init__(self, vision_tower: nn.Module):
        super().__init__()
        self.patch_embedding = vision_tower.embeddings.patch_embedding
        self.position_embedding = vision_tower.embeddings.position_embedding
        self.layers = vision_tower.encoder.layers
        self.post_layernorm = vision_tower.post_layernorm
        self.num_heads = vision_tower.config.num_attention_heads
        self.head_dim = vision_tower.config.hidden_size // self.num_heads

    def forward(self, pixel_values, patch_attention_mask, position_ids):
        hidden_states = self.patch_embedding(pixel_values).flatten(2).transpose(1, 2)
        hidden_states = hidden_states + self.position_embedding(position_ids)
        batch, num_patches = position_ids.shape
        # Padding patches (mask == 0) are not attended to.
        mask = patch_attention_mask.reshape(batch, 1, 1, num_patches)
        mask = torch.where(mask > 0, 0.0, _MASKED).to(hidden_states.dtype)

        for layer in self.layers:
            attention = layer.self_attn
            normed = layer.layer_norm1(hidden_states)
            query, key, value = (
                projection(normed).view(batch, num_patches, self.num_heads, self.head_dim).transpose(1, 2)
                for projection in (attention.q_proj, attention.k_proj, attention.v_proj)
            )
            output = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
            output = output.transpose(1, 2).reshape(batch, num_patches, self.num_heads * self.head_dim)
            hidden_states = hidden_states + attention.out_proj(output)
            hidden_states = hidden_states + layer.mlp(layer.layer_norm2(hidden_states))
        return self.post_layernorm(hidden_states)


class Resampler(nn.Module):
    """Perceiver resampler: learned queries cross-attend to the vision features of one image or video frame group."""

    def __init__(self, resampler: nn.Module):
        super().__init__()
        self.kv_proj = resampler.kv_proj
        self.ln_kv = resampler.ln_kv
        self.ln_q = resampler.ln_q
        self.ln_post = resampler.ln_post
        self.query = resampler.query
        self.proj = resampler.proj
        attention = resampler.attn
        self.num_heads = attention.num_heads
        self.head_dim = attention.head_dim
        self.num_queries = resampler.num_queries
        # nn.MultiheadAttention stores the Q, K and V projections as one tensor.
        self.q_proj, self.k_proj, self.v_proj = _split_linear(attention.in_proj_weight, attention.in_proj_bias, 3)
        self.out_proj = attention.out_proj

    def forward(self, image_feature, pos_embed, key_padding_mask):
        batch, num_patches = key_padding_mask.shape
        features = self.ln_kv(self.kv_proj(image_feature))
        queries = self.ln_q(self.query).unsqueeze(0).expand(batch, -1, -1)
        query = self.q_proj(queries).view(batch, self.num_queries, self.num_heads, self.head_dim).transpose(1, 2)
        # The position embeddings [patches, batch, hidden] are added to the keys only.
        key = self.k_proj(features + pos_embed.transpose(0, 1))
        key = key.view(batch, num_patches, self.num_heads, self.head_dim).transpose(1, 2)
        value = self.v_proj(features).view(batch, num_patches, self.num_heads, self.head_dim).transpose(1, 2)
        # The mask is additive; the pipeline chooses the padding value expected by the model version.
        output = F.scaled_dot_product_attention(
            query, key, value, attn_mask=key_padding_mask[:, None, None, :].to(query.dtype)
        )
        output = output.transpose(1, 2).reshape(batch, self.num_queries, self.num_heads * self.head_dim)
        return self.ln_post(self.out_proj(output)) @ self.proj


class LanguageModel(nn.Module):
    """Qwen2 (MiniCPM-o 2.6) or Qwen3 (MiniCPM-o 4.5) decoder with a flat KV cache."""

    def __init__(self, llm: nn.Module):
        super().__init__()
        self.layers = llm.model.layers
        self.norm = llm.model.norm
        self.lm_head = llm.lm_head
        config = llm.config
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = self.layers[0].self_attn.head_dim
        self.register_buffer("inv_freq", llm.model.rotary_emb.inv_freq.float().clone(), persistent=False)

    def _repeat_kv(self, states: torch.Tensor) -> torch.Tensor:
        repeats = self.num_heads // self.num_kv_heads
        if repeats == 1:
            return states
        return states[:, :, None, :, :].expand(-1, -1, repeats, -1, -1).flatten(1, 2)

    def forward(self, inputs_embeds, attention_mask, position_ids, past_key_values):
        # The batch size is never read explicitly: torch.export may take it from the shape of attention_mask, an
        # input the SDPA -> PagedAttention transformation removes.
        seq_len = position_ids.shape[1]
        past_len = past_key_values[0].shape[-2]

        angles = (self.inv_freq[None, :, None] @ position_ids[:, None, :].float()).transpose(1, 2)
        angles = torch.cat((angles, angles), dim=-1)
        cos = angles.cos().unsqueeze(1).to(inputs_embeds.dtype)
        sin = angles.sin().unsqueeze(1).to(inputs_embeds.dtype)

        # Causal attention over the cache and the new tokens, without the padding tokens.
        q_positions = torch.arange(seq_len, device=inputs_embeds.device) + past_len
        kv_positions = torch.arange(attention_mask.shape[1], device=inputs_embeds.device)
        allowed = (kv_positions[None, :] <= q_positions[:, None])[None] & attention_mask[:, None, :].bool()
        mask = torch.where(allowed[:, None], 0.0, _MASKED).to(inputs_embeds.dtype)

        hidden_states = inputs_embeds
        presents = []
        for index, layer in enumerate(self.layers):
            attention = layer.self_attn
            normed = _rms_norm(hidden_states, layer.input_layernorm)
            query = attention.q_proj(normed).unflatten(-1, (self.num_heads, self.head_dim))
            key = attention.k_proj(normed).unflatten(-1, (self.num_kv_heads, self.head_dim))
            value = attention.v_proj(normed).unflatten(-1, (self.num_kv_heads, self.head_dim))
            # Qwen3 normalizes the query and key heads, Qwen2 does not.
            if hasattr(attention, "q_norm"):
                query, key = _rms_norm(query, attention.q_norm), _rms_norm(key, attention.k_norm)
            query, key, value = query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
            query = query * cos + _rotate_half(query) * sin
            key = key * cos + _rotate_half(key) * sin
            key = torch.cat([past_key_values[2 * index], key], dim=-2)
            value = torch.cat([past_key_values[2 * index + 1], value], dim=-2)
            presents += [key, value]

            output = F.scaled_dot_product_attention(query, self._repeat_kv(key), self._repeat_kv(value), attn_mask=mask)
            output = output.transpose(1, 2).flatten(2)
            hidden_states = hidden_states + attention.o_proj(output)

            mlp = layer.mlp
            normed = _rms_norm(hidden_states, layer.post_attention_layernorm)
            hidden_states = hidden_states + mlp.down_proj(mlp.act_fn(mlp.gate_proj(normed)) * mlp.up_proj(normed))

        logits = self.lm_head(_rms_norm(hidden_states, self.norm))
        return (logits, *presents)
