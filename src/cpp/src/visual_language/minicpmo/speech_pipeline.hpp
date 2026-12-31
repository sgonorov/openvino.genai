// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "omni/speech_pipeline_base.hpp"
#include "openvino/genai/common_types.hpp"
#include "openvino/runtime/infer_request.hpp"
#include "visual_language/vlm_model_source.hpp"

namespace ov::genai {

/// @brief Speech output of MiniCPM-o: a TTS language model, conditioned on the text of the answer and the hidden states
/// of the language model, emits audio codes which a flow matching model and HiFT turn into a 24 kHz waveform in the
/// voice of system_ref_audio.wav.
class MiniCPMOSpeechPipeline : public OmniSpeechPipelineBase {
public:
    MiniCPMOSpeechPipeline(const std::filesystem::path& model_dir,
                           const std::string& device,
                           const ov::AnyMap& properties);

    MiniCPMOSpeechPipeline(const ModelsMap& models_map,
                           const std::filesystem::path& config_dir_path,
                           const std::map<std::string, std::string>& device_mapping,
                           const std::string& default_device,
                           const ov::AnyMap& properties);

    bool is_available() const override {
        return m_available;
    }

    bool supports_text_streaming() const override {
        return false;
    }

    void validate_config(const OmniTalkerSpeechConfig& config) const override;

    TalkerResults generate_speech(const std::vector<int64_t>& full_token_ids,
                                  const std::vector<ov::Tensor>& hidden_states,
                                  const OmniSpeechStreamerVariant& speech_streamer,
                                  const OmniTalkerSpeechConfig& config) override;

    TalkerResults generate_speech(const std::shared_ptr<OmniTextSourceBase>& text_source,
                                  const OmniSpeechStreamerVariant& speech_streamer,
                                  const OmniTalkerSpeechConfig& config) override;

    std::vector<std::string> list_speakers() const override;

    ov::Tensor get_speaker_embedding(const std::string& name) const override;

private:
    struct Voice {
        std::vector<int64_t> codes;
        ov::Tensor embedding;  // [1, 192]
        ov::Tensor mel;        // [1, codes.size() * up_rate, 80]
    };

    void load(const VLMModelSource& source,
              const std::map<std::string, std::string>& device_mapping,
              const std::string& default_device,
              const ov::AnyMap& properties);

    /// @brief Features of the default voice, computed on the first request.
    const Voice& voice();

    /// @brief [1, tokens + 2, hidden] input of the TTS, or nullopt when the answer has nothing to say.
    std::optional<ov::Tensor> conditioning(const std::vector<int64_t>& full_token_ids,
                                           const std::vector<ov::Tensor>& hidden_states);

    std::vector<int64_t> generate_codes(const ov::Tensor& inputs_embeds,
                                        const OmniTalkerSpeechConfig& config,
                                        std::mt19937& rng);

    ov::Tensor vocode(const std::vector<int64_t>& codes, std::mt19937& rng);

    std::filesystem::path m_config_dir;
    bool m_available = false;

    int64_t m_tts_bos_token_id = -1;
    int64_t m_tts_eos_token_id = -1;
    int64_t m_text_eos_token_id = -1;
    int64_t m_audio_bos_token_id = -1;
    int64_t m_audio_eos_code = -1;
    size_t m_n_fft = 16;
    size_t m_hop_length = 4;
    size_t m_n_timesteps = 10;
    size_t m_up_rate = 2;
    float m_cfg_rate = 0.7f;
    float m_audio_limit = 0.99f;

    ov::InferRequest m_tts;
    ov::InferRequest m_tts_text_embeddings;
    ov::InferRequest m_tts_audio_embeddings;
    ov::InferRequest m_tts_projector;
    ov::InferRequest m_flow_encoder;
    ov::InferRequest m_flow_estimator;
    std::shared_ptr<ov::Model> m_hift_model;
    std::string m_hift_device;
    ov::AnyMap m_hift_properties;
    ov::InferRequest m_speaker_encoder;
    ov::InferRequest m_speech_code_encoder;

    std::optional<Voice> m_voice;
    // The infer requests are shared by all calls.
    std::mutex m_mutex;
};

}  // namespace ov::genai
