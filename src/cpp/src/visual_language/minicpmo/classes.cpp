// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "visual_language/minicpmo/classes.hpp"

#include <algorithm>
#include <cmath>
#include <string_view>

#include "openvino/genai/chat_history.hpp"
#include "openvino/genai/visual_language/perf_metrics.hpp"
#include "openvino/op/identity.hpp"
#include "utils.hpp"
#include "visual_language/vlm_utils.hpp"

namespace ov::genai {

namespace {

const std::string AUDIO_NATIVE_TAG = "<audio>./</audio>";
const std::string AUDIO_START_TAG = "<|audio_start|>";
const std::string AUDIO_PAD_TAG = "<unk>";
const std::string AUDIO_END_TAG = "<|audio_end|>";
const std::string AUDIO_ENCODER_NAME = "audio_encoder";

constexpr size_t SAMPLING_RATE = 16000;
constexpr size_t HOP_LENGTH = 160;
constexpr size_t N_FFT = 400;
constexpr size_t MEL_BINS = 80;
// The encoder takes at most 30 s, longer audio is encoded in consecutive chunks.
constexpr size_t CHUNK_SAMPLES = 30 * SAMPLING_RATE;
// Convolution with stride 2 and then average pooling, see MiniCPMO._get_feat_extract_output_lengths.
constexpr size_t POOL_STEP = 5;

size_t mel_frames(size_t samples) {
    return (samples + HOP_LENGTH - 1) / HOP_LENGTH;
}

bool ends_with(const std::string& text, std::string_view suffix) {
    return text.size() >= suffix.size() && text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

}  // namespace

size_t minicpmo_audio_tokens(size_t samples) {
    const size_t frames = mel_frames(samples);
    if (frames == 0) {
        return 0;
    }
    const size_t cnn_frames = (frames - 1) / 2 + 1;
    return cnn_frames < POOL_STEP ? 0 : (cnn_frames - POOL_STEP) / POOL_STEP + 1;
}

void add_speech_hidden_states_output(const std::shared_ptr<ov::Model>& language_model,
                                     const std::filesystem::path& config_dir) {
    const auto config = utils::from_config_json_if_exists<VLMConfig>(config_dir, "config.json");
    if (config.model_type != VLMModelType::MINICPM || !config.enable_audio_output) {
        return;
    }
    std::shared_ptr<ov::Node> hidden_states;
    for (const auto& result : language_model->get_results()) {
        const auto& names = result->output(0).get_names();
        if (names.count("intermediate_hidden_states")) {
            return;
        }
        if (names.count("hidden_states")) {
            hidden_states = result;
        }
    }
    OPENVINO_ASSERT(hidden_states,
                    "The language model has no hidden_states output, which speech output needs. Re-export the model.");
    // A separate node, so that the two outputs keep their own names.
    auto alias = std::make_shared<ov::op::v16::Identity>(hidden_states->input_value(0));
    alias->set_friendly_name("intermediate_hidden_states");
    alias->output(0).set_names({"intermediate_hidden_states"});
    language_model->add_results({std::make_shared<ov::op::v0::Result>(alias)});
    language_model->validate_nodes_and_infer_types();
}

InputsEmbedderMiniCPMO::InputsEmbedderMiniCPMO(const VLMConfig& vlm_config,
                                               const VLMModelSource& source,
                                               const Tokenizer& tokenizer,
                                               const std::string& device,
                                               const ov::AnyMap device_config)
    : InputsEmbedderMiniCPM(vlm_config, source, tokenizer, device, device_config) {
    if (!source.has_model(AUDIO_ENCODER_NAME)) {
        return;
    }
    auto compiled_model =
        source.compile_model(AUDIO_ENCODER_NAME,
                             device,
                             utils::get_model_properties(device_config, AUDIO_ENCODER_NAME, device));
    utils::print_compiled_model_properties(compiled_model, "VLM audio encoder model");
    m_audio_encoder = std::make_unique<CircularBufferQueue<ov::InferRequest>>(
        compiled_model.get_property(ov::optimal_number_of_infer_requests),
        [&compiled_model]() -> ov::InferRequest {
            return compiled_model.create_infer_request();
        });
}

std::vector<EncodedAudio> InputsEmbedderMiniCPMO::encode_audios(const std::vector<ov::Tensor>& audios) {
    if (audios.empty()) {
        return {};
    }
    OPENVINO_ASSERT(m_audio_encoder,
                    "Audio input was provided but this model has no audio encoder. Export the model with its "
                    "audio tower (openvino_audio_encoder_model.xml) to use audio.");

    std::vector<EncodedAudio> encoded;
    encoded.reserve(audios.size());
    for (const auto& audio : audios) {
        // An empty input keeps its slot: dropping it would shift every later <ov_genai_audio_N> index.
        if (audio.get_size() == 0) {
            encoded.push_back({ov::Tensor(), 0});
            continue;
        }
        OPENVINO_ASSERT(audio.get_element_type() == ov::element::f32 && audio.get_shape().size() == 1,
                        "Audio input must be a 1-D float32 tensor of 16 kHz mono samples, got ",
                        audio.get_element_type(),
                        " ",
                        audio.get_shape());
        const size_t samples = audio.get_size();

        std::vector<float> features;
        size_t num_tokens = 0;
        size_t hidden_size = 0;
        for (size_t begin = 0; begin < samples; begin += CHUNK_SAMPLES) {
            const size_t length = std::min(CHUNK_SAMPLES, samples - begin);
            const size_t frames = mel_frames(length);
            const size_t chunk_tokens = minicpmo_audio_tokens(length);
            if (chunk_tokens == 0) {
                continue;
            }
            // The reference pads the chunk with silence to 30 s before the STFT and keeps the frames of the audio.
            std::vector<float> padded(length + N_FFT + HOP_LENGTH, 0.0f);
            std::copy_n(audio.data<const float>() + begin, length, padded.begin());
            const WhisperFeatures mel = m_feature_extractor.extract(padded, false);

            ov::Tensor input_features(ov::element::f32, {1, MEL_BINS, frames});
            for (size_t bin = 0; bin < MEL_BINS; ++bin) {
                std::copy_n(mel.data.begin() + bin * mel.n_frames,
                            frames,
                            input_features.data<float>() + bin * frames);
            }
            ov::Tensor feature_lens(ov::element::i64, {1});
            feature_lens.data<int64_t>()[0] = static_cast<int64_t>(frames);

            CircularBufferQueueElementGuard<ov::InferRequest> guard(m_audio_encoder.get());
            ov::InferRequest& encoder = guard.get();
            encoder.set_tensor("input_features", input_features);
            encoder.set_tensor("audio_feature_lens", feature_lens);
            encoder.infer();
            const ov::Tensor output = encoder.get_output_tensor();
            const ov::Shape& shape = output.get_shape();
            OPENVINO_ASSERT(shape.size() == 3 && shape[1] >= chunk_tokens,
                            "Unexpected audio encoder output shape ",
                            shape);
            hidden_size = shape[2];
            features.insert(features.end(),
                            output.data<const float>(),
                            output.data<const float>() + chunk_tokens * hidden_size);
            num_tokens += chunk_tokens;
        }
        if (num_tokens == 0) {
            encoded.push_back({ov::Tensor(), 0});
            continue;
        }
        ov::Tensor audio_features(ov::element::f32, {num_tokens, hidden_size});
        std::copy(features.begin(), features.end(), audio_features.data<float>());
        encoded.push_back({audio_features, num_tokens});
    }
    return encoded;
}

NormalizedPrompt InputsEmbedderMiniCPMO::normalize_prompt(const std::string& prompt,
                                                          size_t base_image_id,
                                                          size_t base_video_id,
                                                          size_t base_audio_id,
                                                          const std::vector<EncodedImage>& images,
                                                          const std::vector<EncodedVideo>& videos,
                                                          const std::vector<EncodedAudio>& audios) const {
    // Audio first: untagged images are then prepended before untagged audio, the order of the reference.
    auto [audio_prompt, audios_sequence] = normalize_media_tags(prompt,
                                                                AUDIO_NATIVE_TAG,
                                                                AUDIO_NATIVE_TAG + '\n',
                                                                base_audio_id,
                                                                audios.size(),
                                                                ModalityType::AUDIO);
    auto result =
        InputsEmbedderMiniCPM::normalize_prompt(audio_prompt, base_image_id, base_video_id, images, videos);
    vlm_utils::expand_audio_tags(result.unified_prompt,
                                 AUDIO_NATIVE_TAG,
                                 AUDIO_START_TAG,
                                 AUDIO_PAD_TAG,
                                 AUDIO_END_TAG,
                                 audios,
                                 audios_sequence,
                                 base_audio_id);
    result.audios_sequence = std::move(audios_sequence);
    return result;
}

int64_t InputsEmbedderMiniCPMO::get_token_id(const std::string& token) {
    const ov::Tensor ids = m_tokenizer.encode(token, ov::genai::add_special_tokens(false)).input_ids;
    OPENVINO_ASSERT(ids.get_size() == 1,
                    "The tokenizer does not encode ",
                    token,
                    " as a single token, so audio cannot be placed in the prompt. Re-export the model.");
    return ids.data<int64_t>()[0];
}

ov::Tensor InputsEmbedderMiniCPMO::get_inputs_embeds(
    const std::string& prompt,
    const std::vector<EncodedImage>& images,
    const std::vector<EncodedVideo>& videos,
    const std::vector<EncodedAudio>& audios,
    VLMPerfMetrics& metrics,
    bool recalculate_merged_embeddings,
    const std::vector<size_t>& image_sequence,
    const std::vector<size_t>& videos_sequence,
    const std::vector<size_t>& audios_sequence,
    const std::vector<std::pair<size_t, size_t>>& history_vision_count) {
    ov::Tensor inputs_embeds = InputsEmbedderMiniCPM::get_inputs_embeds(prompt,
                                                                        images,
                                                                        videos,
                                                                        metrics,
                                                                        recalculate_merged_embeddings,
                                                                        image_sequence,
                                                                        videos_sequence,
                                                                        history_vision_count);
    if (audios_sequence.empty()) {
        return inputs_embeds;
    }

    // <unk> is also the placeholder of the image features: keep it only between the audio boundaries.
    const int64_t start_id = get_token_id(AUDIO_START_TAG);
    const int64_t end_id = get_token_id(AUDIO_END_TAG);
    const int64_t pad_id = get_token_id(AUDIO_PAD_TAG);
    std::vector<int64_t> audio_ids(m_last_input_ids.size(), -1);
    bool inside_audio = false;
    for (size_t i = 0; i < m_last_input_ids.size(); ++i) {
        const int64_t id = m_last_input_ids[i];
        inside_audio = id != end_id && (inside_audio || id == start_id);
        if (inside_audio && id == pad_id) {
            audio_ids[i] = id;
        }
    }
    vlm_utils::merge_audio_embeddings(inputs_embeds, audio_ids, audios, audios_sequence, pad_id);
    return inputs_embeds;
}

ov::Tensor InputsEmbedderMiniCPMO::apply_chat_template_tokenize(const std::string& prompt, VLMPerfMetrics& metrics) {
    // apply_chat_template=false leaves the whole prompt, including <|tts_bos|>, to the caller.
    if (!m_speech_reply || m_prompt_formatting == PromptFormatting::Raw) {
        return InputsEmbedderMiniCPM::apply_chat_template_tokenize(prompt, metrics);
    }
    std::string templated = prompt;
    if (m_prompt_formatting == PromptFormatting::NeedsTemplate && !m_is_chat_conversation) {
        templated = m_tokenizer.apply_chat_template(ChatHistory({{{"role", "user"}, {"content", prompt}}}), true);
    }
    // The reference asks for a spoken reply with enable_thinking=false and use_tts_template=true.
    if (ends_with(templated, "<|im_start|>assistant\n")) {
        templated += "<think>\n\n</think>\n\n";
    }
    if (ends_with(templated, "</think>\n\n")) {
        templated += "<|tts_bos|>";
    }
    const PromptFormatting formatting = m_prompt_formatting;
    m_prompt_formatting = PromptFormatting::AlreadyTemplated;
    ov::Tensor input_ids = InputsEmbedderMiniCPM::apply_chat_template_tokenize(templated, metrics);
    m_prompt_formatting = formatting;
    return input_ids;
}

}  // namespace ov::genai
