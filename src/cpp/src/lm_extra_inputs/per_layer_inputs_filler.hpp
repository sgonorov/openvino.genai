// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <cstring>
#include <functional>

#include <openvino/runtime/tensor.hpp>

#include "sequence_group.hpp"

namespace ov::genai {

/**
 * @brief Per-forward-call context for per-layer embedding inputs (e.g. Gemma4).
 */
struct PerLayerInputsContext {
    size_t num_hidden_layers = 0;
    size_t hidden_size = 0;
    size_t per_token_size = 0; // num_hidden_layers * hidden_size

    std::function<ov::Tensor(const ov::Tensor& input_ids)> embeds_callback;

    size_t filled_tokens_offset = 0;
    bool has_per_layer_inputs = false;

    void init(
        const ov::Tensor& initial_per_layer_inputs,
        const std::function<ov::Tensor(const ov::Tensor&)>& per_layer_embeddings_callback
    ) {
        if (!initial_per_layer_inputs) {
            return;
        }

        OPENVINO_ASSERT(per_layer_embeddings_callback,
            "per_layer_embeddings_callback is not set while per_layer_inputs is provided");
        OPENVINO_ASSERT(initial_per_layer_inputs.get_element_type() == ov::element::f32,
            "per_layer_inputs must have element type f32");

        const auto& initial_per_layer_inputs_shape = initial_per_layer_inputs.get_shape();

        OPENVINO_ASSERT(initial_per_layer_inputs_shape.size() == 4 && initial_per_layer_inputs_shape[0] == 1,
            "initial_per_layer_inputs must have shape [1, tokens, num_hidden_layers, hidden_size]");

        num_hidden_layers = initial_per_layer_inputs_shape.at(2);
        hidden_size = initial_per_layer_inputs_shape.at(3);
        per_token_size = num_hidden_layers * hidden_size;
        embeds_callback = per_layer_embeddings_callback;
        has_per_layer_inputs = true;
    }

    void fill_per_layer_inputs(
        ov::Tensor& per_layer_inputs,
        const SequenceGroup::CPtr& sequence_group,
        Sequence::CPtr sequence
    ) {
        const size_t num_scheduled_tokens = sequence_group->get_num_scheduled_tokens();
        const size_t num_processed_tokens = sequence_group->get_num_processed_tokens();
        const size_t prompt_len = sequence_group->get_prompt_len();

        float* dst = per_layer_inputs.data<float>() + filled_tokens_offset * per_token_size;
        const size_t bytes_to_copy = num_scheduled_tokens * per_token_size * sizeof(float);

        // Initial per_layer_inputs and per_layer_inputs_callback output have shape [1, total_num_tokens, num_hidden_layers, hidden_size].
        // PA model expects [total_num_tokens, 1, num_hidden_layers, hidden_size] input shape.
        if (num_processed_tokens < prompt_len) {
            // prompt phase: copy from stored per_layer_inputs
            const auto& initial_per_layer_inputs = sequence_group->get_per_layer_inputs();
            OPENVINO_ASSERT(initial_per_layer_inputs, "per_layer_inputs not stored for sequence group in prompt phase");
            OPENVINO_ASSERT(initial_per_layer_inputs.get_element_type() == ov::element::f32,
                "per_layer_inputs must have element type f32");
            OPENVINO_ASSERT(initial_per_layer_inputs.get_size() >= (num_processed_tokens + num_scheduled_tokens) * per_token_size,
                "stored per_layer_inputs is smaller than required scheduled window");
            const float* src = initial_per_layer_inputs.data<const float>() + num_processed_tokens * per_token_size;
            std::memcpy(dst, src, bytes_to_copy);
        } else {
            // generation phase: call callback to get per-layer embeddings
            const auto& generated_ids = sequence->get_generated_ids();
            ov::Tensor input_ids(ov::element::i64, {1, num_scheduled_tokens});
            int64_t* input_ids_data = input_ids.data<int64_t>();
            for (size_t i = 0; i < num_scheduled_tokens; ++i) {
                input_ids_data[i] = generated_ids[num_processed_tokens + i - prompt_len];
            }
            const ov::Tensor per_layer_embeds = embeds_callback(input_ids);
            OPENVINO_ASSERT(per_layer_embeds.get_element_type() == ov::element::f32,
                "per_layer_embeddings_callback must return a tensor with element type f32");
             OPENVINO_ASSERT(per_layer_embeds.get_size() >= num_scheduled_tokens * per_token_size,
                "per-layer embeddings tensor is smaller than required scheduled window");
            const float* src = per_layer_embeds.data<const float>();
            std::memcpy(dst, src, bytes_to_copy);
        }

        filled_tokens_offset += num_scheduled_tokens;
    }
};

}  // namespace ov::genai
