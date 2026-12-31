// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <memory>

#include "circular_buffer_queue.hpp"
#include "visual_language/minicpm/classes.hpp"
#include "whisper/feature_extractor.hpp"

namespace ov::genai {

/// @brief The TTS of MiniCPM-o is conditioned on the hidden states of the language model. Continuous batching collects
/// them from an output named intermediate_hidden_states, so alias the hidden_states output of the export with it.
void add_speech_hidden_states_output(const std::shared_ptr<ov::Model>& language_model,
                                     const std::filesystem::path& config_dir);

/// @brief Number of audio placeholders of one chunk of at most 30 s of 16 kHz audio.
size_t minicpmo_audio_tokens(size_t samples);

/// @brief MiniCPM-o is MiniCPM-V with audio input: the features of a Whisper style encoder replace the placeholders
/// between <|audio_start|> and <|audio_end|>.
class InputsEmbedderMiniCPMO : public InputsEmbedderMiniCPM {
public:
    InputsEmbedderMiniCPMO(const VLMConfig& vlm_config,
                           const VLMModelSource& source,
                           const Tokenizer& tokenizer,
                           const std::string& device,
                           const ov::AnyMap device_config);

    std::vector<EncodedAudio> encode_audios(const std::vector<ov::Tensor>& audios) override;

    using InputsEmbedderMiniCPM::normalize_prompt;

    NormalizedPrompt normalize_prompt(const std::string& prompt,
                                      size_t base_image_id,
                                      size_t base_video_id,
                                      size_t base_audio_id,
                                      const std::vector<EncodedImage>& images,
                                      const std::vector<EncodedVideo>& videos,
                                      const std::vector<EncodedAudio>& audios) const override;

    using InputsEmbedderMiniCPM::get_inputs_embeds;

    ov::Tensor get_inputs_embeds(const std::string& prompt,
                                 const std::vector<EncodedImage>& images,
                                 const std::vector<EncodedVideo>& videos,
                                 const std::vector<EncodedAudio>& audios,
                                 VLMPerfMetrics& metrics,
                                 bool recalculate_merged_embeddings,
                                 const std::vector<size_t>& image_sequence,
                                 const std::vector<size_t>& videos_sequence,
                                 const std::vector<size_t>& audios_sequence,
                                 const std::vector<std::pair<size_t, size_t>>& history_vision_count) override;

protected:
    ov::Tensor apply_chat_template_tokenize(const std::string& prompt, VLMPerfMetrics& metrics) override;

private:
    int64_t get_token_id(const std::string& token);

    // Unset when the export has no audio encoder; audio input then throws.
    std::unique_ptr<CircularBufferQueue<ov::InferRequest>> m_audio_encoder;
    WhisperFeatureExtractor m_feature_extractor{80, 16000, 400, 160};
};

}  // namespace ov::genai
