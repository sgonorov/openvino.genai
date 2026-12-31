// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/genai/omni/speech_streamer_base.hpp"
#include "openvino/genai/omni/talker_results.hpp"
#include "openvino/genai/omni/talker_speech_config.hpp"
#include "openvino/genai/omni/text_source_base.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov::genai {

/// @brief A speech stack Talker runs on the finished answer of the language model.
class OmniSpeechPipelineBase {
public:
    virtual ~OmniSpeechPipelineBase() = default;

    /// @brief Whether all speech submodels were loaded.
    virtual bool is_available() const = 0;

    /// @brief Reject the speech config fields the model cannot honor.
    virtual void validate_config(const OmniTalkerSpeechConfig& config) const = 0;

    /// @param full_token_ids Prompt and generated token ids of the answer.
    /// @param hidden_states Language model hidden states, one tensor per token, indexed by absolute position.
    virtual TalkerResults generate_speech(const std::vector<int64_t>& full_token_ids,
                                          const std::vector<ov::Tensor>& hidden_states,
                                          const OmniSpeechStreamerVariant& speech_streamer,
                                          const OmniTalkerSpeechConfig& config) = 0;

    /// @brief Whether speech can start from the language model stream, see GenerationConfig::stream_text2speech.
    virtual bool supports_text_streaming() const {
        return true;
    }

    /// @brief Speech from the language model stream, while it is still generating. Optional.
    virtual TalkerResults generate_speech(const std::shared_ptr<OmniTextSourceBase>& text_source,
                                          const OmniSpeechStreamerVariant& speech_streamer,
                                          const OmniTalkerSpeechConfig& config) = 0;

    virtual std::vector<std::string> list_speakers() const = 0;

    virtual ov::Tensor get_speaker_embedding(const std::string& name) const = 0;
};

}  // namespace ov::genai
