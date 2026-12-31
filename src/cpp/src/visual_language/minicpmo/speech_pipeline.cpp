// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#ifdef _WIN32
#    define _USE_MATH_DEFINES
#endif

#include "visual_language/minicpmo/speech_pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>

#include <nlohmann/json.hpp>

#include "logger.hpp"
#include "openvino/op/random_uniform.hpp"
#include "omni/speech_streamer_utils.hpp"
#include "openvino/genai/visual_language/pipeline.hpp"
#include "utils.hpp"
#include "visual_language/minicpmo/voice_features.hpp"

namespace ov::genai {

namespace {

constexpr char REFERENCE_VOICE_FILE[] = "system_ref_audio.wav";
constexpr size_t SAMPLES_PER_HOP_AT_CODE_RATE = 960;  // 24 kHz / 25 audio codes per second

// Sampling of the reference TTS (MiniCPMTTS.generate), overridable through OmniTalkerSpeechConfig.
constexpr float TTS_TEMPERATURE = 0.8f;
constexpr size_t TTS_TOP_K = 25;
constexpr float TTS_TOP_P = 0.85f;
constexpr float TTS_REPETITION_PENALTY = 1.05f;
constexpr size_t TTS_REPETITION_WINDOW = 16;
constexpr size_t TTS_MIN_TOKENS_TO_KEEP = 3;
constexpr size_t TTS_MIN_NEW_TOKENS = 50;
constexpr size_t TTS_MAX_NEW_TOKENS = 2048;

ov::Tensor i64_tensor(const std::vector<int64_t>& values) {
    ov::Tensor tensor(ov::element::i64, {1, values.size()});
    std::copy(values.begin(), values.end(), tensor.data<int64_t>());
    return tensor;
}

ov::Tensor zeros(const ov::Shape& shape) {
    ov::Tensor tensor(ov::element::f32, shape);
    std::memset(tensor.data(), 0, tensor.get_byte_size());
    return tensor;
}

ov::Tensor copy_of(const ov::Tensor& tensor) {
    ov::Tensor copy(tensor.get_element_type(), tensor.get_shape());
    tensor.copy_to(copy);
    return copy;
}

void seed_random_nodes(ov::Model& model) {
    // With both seeds zero the values differ on every inference.
    for (const auto& node : model.get_ops()) {
        if (auto random = ov::as_type_ptr<ov::op::v8::RandomUniform>(node)) {
            random->set_global_seed(1);
        }
    }
}

int64_t sample_code(const float* logits,
                    size_t vocab_size,
                    float temperature,
                    size_t top_k,
                    float repetition_penalty,
                    const std::vector<int64_t>& codes,
                    int64_t suppressed_code,
                    std::mt19937& rng) {
    std::vector<float> scores(logits, logits + vocab_size);
    // top_k == 1 is greedy search, which like the reference applies no processors.
    const bool greedy = top_k == 1;
    if (!greedy) {
        std::vector<size_t> counts(vocab_size, 0);
        const size_t window = std::min(codes.size(), TTS_REPETITION_WINDOW);
        for (size_t i = codes.size() - window; i < codes.size(); ++i) {
            ++counts[codes[i]];
        }
        for (size_t i = 0; i < vocab_size; ++i) {
            scores[i] /= temperature;
            if (counts[i] > 0) {
                const float penalty = std::pow(repetition_penalty, static_cast<float>(counts[i]));
                scores[i] = scores[i] < 0 ? scores[i] * penalty : scores[i] / penalty;
            }
        }
    }
    constexpr float REMOVED = -std::numeric_limits<float>::infinity();
    if (greedy) {
        if (suppressed_code >= 0) {
            scores[suppressed_code] = REMOVED;
        }
        return std::distance(scores.begin(), std::max_element(scores.begin(), scores.end()));
    }

    std::vector<size_t> order(vocab_size);
    std::iota(order.begin(), order.end(), size_t{0});
    std::sort(order.begin(), order.end(), [&scores](size_t left, size_t right) {
        return scores[left] > scores[right];
    });
    // Softmax of the sorted scores, then top_p followed by top_k.
    std::vector<double> probabilities(vocab_size);
    double total = 0.0;
    for (size_t i = 0; i < vocab_size; ++i) {
        probabilities[i] = std::exp(static_cast<double>(scores[order[i]] - scores[order[0]]));
        total += probabilities[i];
    }
    size_t kept = 0;
    for (double cumulative = 0.0; kept < vocab_size && cumulative < TTS_TOP_P * total; ++kept) {
        cumulative += probabilities[kept];
    }
    kept = std::max(kept, TTS_MIN_TOKENS_TO_KEEP);
    kept = std::min({kept, std::max(top_k, TTS_MIN_TOKENS_TO_KEEP), vocab_size});
    probabilities.resize(kept);
    for (size_t i = 0; i < kept; ++i) {
        if (static_cast<int64_t>(order[i]) == suppressed_code) {
            probabilities[i] = 0.0;
        }
    }
    std::discrete_distribution<size_t> distribution(probabilities.begin(), probabilities.end());
    return static_cast<int64_t>(order[distribution(rng)]);
}

}  // namespace

MiniCPMOSpeechPipeline::MiniCPMOSpeechPipeline(const std::filesystem::path& model_dir,
                                               const std::string& device,
                                               const ov::AnyMap& properties)
    : m_config_dir(model_dir) {
    load(VLMDirectoryModelSource(model_dir), {}, device, properties);
}

MiniCPMOSpeechPipeline::MiniCPMOSpeechPipeline(const ModelsMap& models_map,
                                               const std::filesystem::path& config_dir_path,
                                               const std::map<std::string, std::string>& device_mapping,
                                               const std::string& default_device,
                                               const ov::AnyMap& properties)
    : m_config_dir(config_dir_path) {
    load(VLMModelsMapSource(models_map, config_dir_path), device_mapping, default_device, properties);
}

void MiniCPMOSpeechPipeline::load(const VLMModelSource& source,
                                  const std::map<std::string, std::string>& device_mapping,
                                  const std::string& default_device,
                                  const ov::AnyMap& user_properties) {
    // The pipeline receives the properties of the whole OmniPipeline, drop the ones only the language model takes.
    ov::AnyMap properties = user_properties;
    properties.erase("ATTENTION_BACKEND");
    properties.erase("scheduler_config");
    utils::extract_extensions_to_core(properties);

    const std::vector<std::pair<std::string, ov::InferRequest*>> models{
        {"tts", &m_tts},
        {"tts_text_embeddings", &m_tts_text_embeddings},
        {"tts_audio_embeddings", &m_tts_audio_embeddings},
        {"tts_projector", &m_tts_projector},
        {"flow_encoder", &m_flow_encoder},
        {"flow_estimator", &m_flow_estimator},
        {"speaker_encoder", &m_speaker_encoder},
        {"speech_code_encoder", &m_speech_code_encoder},
    };
    if (!source.has_model("hift") || !std::all_of(models.begin(), models.end(), [&source](const auto& model) {
            return source.has_model(model.first);
        })) {
        return;
    }

    std::ifstream stream(source.get_config_dir() / "config.json");
    OPENVINO_ASSERT(stream.is_open(), "Failed to open config.json in ", source.get_config_dir());
    const auto config = nlohmann::json::parse(stream);
    const auto& speech = config.at("speech_config");
    const auto& tts = config.at("tts_config");
    m_tts_bos_token_id = speech.at("tts_bos_token_id").get<int64_t>();
    m_tts_eos_token_id = speech.at("tts_eos_token_id").get<int64_t>();
    m_n_fft = speech.at("n_fft").get<size_t>();
    m_hop_length = speech.at("hop_length").get<size_t>();
    m_n_timesteps = speech.at("n_timesteps").get<size_t>();
    m_up_rate = speech.at("up_rate").get<size_t>();
    m_cfg_rate = speech.at("cfg_rate").get<float>();
    m_audio_limit = speech.at("audio_limit").get<float>();
    m_text_eos_token_id = tts.at("text_eos_token_id").get<int64_t>();
    m_audio_bos_token_id = tts.at("audio_bos_token_id").get<int64_t>();
    m_audio_eos_code = tts.at("num_audio_tokens").get<int64_t>() - 1;

    for (const auto& [name, request] : models) {
        const auto mapped = device_mapping.find(name);
        const std::string& device = mapped != device_mapping.end() ? mapped->second : default_device;
        const ov::AnyMap model_properties = utils::get_model_properties(properties, name, device);
        auto compiled = source.compile_model(name, device, model_properties);
        utils::print_compiled_model_properties(compiled, name.c_str());
        *request = compiled.create_infer_request();
    }

    const auto mapped = device_mapping.find("hift");
    m_hift_device = mapped != device_mapping.end() ? mapped->second : default_device;
    m_hift_properties = utils::get_model_properties(properties, "hift", m_hift_device);
    m_hift_model = source.read_model("hift", m_hift_properties);
    seed_random_nodes(*m_hift_model);
    m_available = true;
}

void MiniCPMOSpeechPipeline::validate_config(const OmniTalkerSpeechConfig& config) const {
    OPENVINO_ASSERT(config.output_mode == SpeechOutputMode::INTERLEAVED,
                    "Talker: output_mode applies to models that emit text and speech in one stream (LFM3-Omni)");
    OPENVINO_ASSERT(std::holds_alternative<std::string>(config.speaker) && std::get<std::string>(config.speaker).empty(),
                    "Talker: MiniCPM-o has only the voice shipped with the model, speaker must not be set");
    OPENVINO_ASSERT(!config.cp_temperature && !config.cp_top_k && !config.cp_repetition_penalty,
                    "Talker: MiniCPM-o has no code predictor, the cp_* fields must not be set");
}

std::vector<std::string> MiniCPMOSpeechPipeline::list_speakers() const {
    return {};
}

ov::Tensor MiniCPMOSpeechPipeline::get_speaker_embedding(const std::string&) const {
    OPENVINO_THROW("Talker: MiniCPM-o has no named speakers");
}

TalkerResults MiniCPMOSpeechPipeline::generate_speech(const std::shared_ptr<OmniTextSourceBase>&,
                                                      const OmniSpeechStreamerVariant& speech_streamer,
                                                      const OmniTalkerSpeechConfig&) {
    SpeechStreamerGuard guard(speech_streamer, is_speech_streamer_active(speech_streamer));
    OPENVINO_THROW_NOT_IMPLEMENTED(
        "MiniCPM-o speaks after the answer is complete, pass the finished VLM result to the talker.");
}

const MiniCPMOSpeechPipeline::Voice& MiniCPMOSpeechPipeline::voice() {
    if (m_voice) {
        return *m_voice;
    }
    const auto features =
        minicpmo::extract_voice_features(minicpmo::read_voice_wav(m_config_dir / REFERENCE_VOICE_FILE));

    Voice voice;
    ov::Tensor length(ov::element::i32, {1});
    length.data<int32_t>()[0] = static_cast<int32_t>(features.log_mel.get_shape()[2]);
    m_speech_code_encoder.set_tensor("feats", features.log_mel);
    m_speech_code_encoder.set_tensor("feats_length", length);
    m_speech_code_encoder.infer();
    const ov::Tensor codes = m_speech_code_encoder.get_output_tensor(0);
    OPENVINO_ASSERT(codes.get_element_type() == ov::element::i32 || codes.get_element_type() == ov::element::i64,
                    "Unexpected speech code type ",
                    codes.get_element_type());
    for (size_t i = 0; i < codes.get_size(); ++i) {
        voice.codes.push_back(codes.get_element_type() == ov::element::i32 ? codes.data<const int32_t>()[i]
                                                                           : codes.data<const int64_t>()[i]);
    }

    m_speaker_encoder.set_tensor("input", features.fbank);
    m_speaker_encoder.infer();
    voice.embedding = copy_of(m_speaker_encoder.get_output_tensor(0));

    // Exactly up_rate mel frames per code, the last frame is repeated if the audio is shorter.
    const size_t frames = voice.codes.size() * m_up_rate;
    const size_t bins = features.mel.get_shape()[2];
    const size_t available = features.mel.get_shape()[1];
    voice.mel = ov::Tensor(ov::element::f32, {1, frames, bins});
    for (size_t frame = 0; frame < frames; ++frame) {
        std::copy_n(features.mel.data<const float>() + std::min(frame, available - 1) * bins,
                    bins,
                    voice.mel.data<float>() + frame * bins);
    }
    m_voice = std::move(voice);
    return *m_voice;
}

std::optional<ov::Tensor> MiniCPMOSpeechPipeline::conditioning(const std::vector<int64_t>& full_token_ids,
                                                               const std::vector<ov::Tensor>& hidden_states) {
    const auto bos = std::find(full_token_ids.rbegin(), full_token_ids.rend(), m_tts_bos_token_id);
    if (bos == full_token_ids.rend()) {
        GENAI_WARN("Speech: the prompt has no <|tts_bos|> token, nothing is spoken");
        return std::nullopt;
    }
    const size_t start = std::distance(bos, full_token_ids.rend());
    size_t end = std::distance(full_token_ids.begin(),
                               std::find(full_token_ids.begin() + start, full_token_ids.end(), m_tts_eos_token_id));
    // The last generated token has no hidden state.
    end = std::min(end, hidden_states.size());
    if (end <= start) {
        return std::nullopt;
    }
    const size_t tokens = end - start;

    m_tts_text_embeddings.set_input_tensor(
        i64_tensor({full_token_ids.begin() + start, full_token_ids.begin() + end}));
    m_tts_text_embeddings.infer();
    const ov::Tensor text_embeds = copy_of(m_tts_text_embeddings.get_output_tensor());

    const size_t llm_hidden_size = hidden_states[start].get_shape().back();
    ov::Tensor llm_hidden(ov::element::f32, {1, tokens, llm_hidden_size});
    for (size_t i = 0; i < tokens; ++i) {
        const ov::Tensor& state = hidden_states[start + i];
        OPENVINO_ASSERT(state.get_element_type() == ov::element::f32 && state.get_size() == llm_hidden_size,
                        "Unexpected language model hidden state ",
                        state.get_element_type(),
                        " ",
                        state.get_shape());
        std::copy_n(state.data<const float>(), llm_hidden_size, llm_hidden.data<float>() + i * llm_hidden_size);
    }
    m_tts_projector.set_input_tensor(llm_hidden);
    m_tts_projector.infer();
    const ov::Tensor projected = m_tts_projector.get_output_tensor();
    OPENVINO_ASSERT(projected.get_shape() == text_embeds.get_shape(),
                    "Text embeddings and projected hidden states of the TTS differ in shape");

    m_tts_text_embeddings.set_input_tensor(i64_tensor({m_text_eos_token_id, m_audio_bos_token_id}));
    m_tts_text_embeddings.infer();
    const ov::Tensor markers = m_tts_text_embeddings.get_output_tensor();

    const size_t hidden_size = text_embeds.get_shape()[2];
    ov::Tensor inputs_embeds(ov::element::f32, {1, tokens + 2, hidden_size});
    float* data = inputs_embeds.data<float>();
    for (size_t i = 0; i < tokens * hidden_size; ++i) {
        data[i] = text_embeds.data<const float>()[i] + projected.data<const float>()[i];
    }
    std::copy_n(markers.data<const float>(), 2 * hidden_size, data + tokens * hidden_size);
    return inputs_embeds;
}

std::vector<int64_t> MiniCPMOSpeechPipeline::generate_codes(const ov::Tensor& inputs_embeds,
                                                            const OmniTalkerSpeechConfig& config,
                                                            std::mt19937& rng) {
    const float temperature = config.talker_temperature.value_or(TTS_TEMPERATURE);
    const size_t top_k = config.talker_top_k.value_or(TTS_TOP_K);
    const float repetition_penalty = config.talker_repetition_penalty.value_or(TTS_REPETITION_PENALTY);
    const size_t max_new_tokens = config.max_new_tokens == std::numeric_limits<size_t>::max()
                                      ? TTS_MAX_NEW_TOKENS
                                      : config.max_new_tokens;

    ov::Tensor beam_idx(ov::element::i32, {1});
    beam_idx.data<int32_t>()[0] = 0;
    m_tts.reset_state();

    std::vector<int64_t> codes;
    ov::Tensor step_embeds = inputs_embeds;
    size_t past_length = 0;
    while (codes.size() < max_new_tokens) {
        const size_t step_length = step_embeds.get_shape()[1];
        const size_t length = past_length + step_length;
        ov::Tensor attention_mask(ov::element::i64, {1, length});
        std::fill_n(attention_mask.data<int64_t>(), length, 1);
        ov::Tensor position_ids(ov::element::i64, {1, step_length});
        std::iota(position_ids.data<int64_t>(),
                  position_ids.data<int64_t>() + step_length,
                  static_cast<int64_t>(past_length));
        m_tts.set_tensor("inputs_embeds", step_embeds);
        m_tts.set_tensor("attention_mask", attention_mask);
        m_tts.set_tensor("position_ids", position_ids);
        m_tts.set_tensor("beam_idx", beam_idx);
        m_tts.infer();
        past_length = length;

        const ov::Tensor logits = m_tts.get_tensor("logits");
        const size_t vocab_size = logits.get_shape().back();
        const int64_t code = sample_code(logits.data<const float>() + logits.get_size() - vocab_size,
                                         vocab_size,
                                         temperature,
                                         top_k,
                                         repetition_penalty,
                                         codes,
                                         codes.size() < TTS_MIN_NEW_TOKENS ? m_audio_eos_code : -1,
                                         rng);
        if (code == m_audio_eos_code) {
            return codes;
        }
        codes.push_back(code);
        m_tts_audio_embeddings.set_input_tensor(i64_tensor({code}));
        m_tts_audio_embeddings.infer();
        step_embeds = m_tts_audio_embeddings.get_output_tensor();
    }
    GENAI_WARN("Speech: reached max tokens (%zu) without the end of audio", max_new_tokens);
    return codes;
}

ov::Tensor MiniCPMOSpeechPipeline::vocode(const std::vector<int64_t>& codes, std::mt19937& rng) {
    const Voice& reference = voice();

    std::vector<int64_t> tokens = reference.codes;
    tokens.insert(tokens.end(), codes.begin(), codes.end());
    m_flow_encoder.set_tensor("token", i64_tensor(tokens));
    m_flow_encoder.set_tensor("embedding", reference.embedding);
    m_flow_encoder.infer();
    const ov::Tensor conditions = m_flow_encoder.get_output_tensor(0);  // [1, frames, bins]
    const ov::Tensor voice_embedding = m_flow_encoder.get_output_tensor(1);
    const size_t frames = conditions.get_shape()[1];
    const size_t bins = conditions.get_shape()[2];
    const size_t prompt_frames = reference.mel.get_shape()[1];
    OPENVINO_ASSERT(frames > prompt_frames, "The flow encoder returned no frames for the answer");

    // Classifier free guidance: the second entry of the batch is the unconditional pass with zero conditions.
    ov::Tensor mu = zeros({2, bins, frames});
    ov::Tensor cond = zeros({2, bins, frames});
    for (size_t frame = 0; frame < frames; ++frame) {
        for (size_t bin = 0; bin < bins; ++bin) {
            mu.data<float>()[bin * frames + frame] = conditions.data<const float>()[frame * bins + bin];
            if (frame < prompt_frames) {
                cond.data<float>()[bin * frames + frame] = reference.mel.data<const float>()[frame * bins + bin];
            }
        }
    }
    const size_t embedding_size = voice_embedding.get_shape()[1];
    ov::Tensor spks = zeros({2, embedding_size});
    std::copy_n(voice_embedding.data<const float>(), embedding_size, spks.data<float>());
    ov::Tensor mask(ov::element::f32, {2, 1, frames});
    std::fill_n(mask.data<float>(), mask.get_size(), 1.0f);

    const size_t size = bins * frames;
    ov::Tensor x(ov::element::f32, {2, bins, frames});
    std::normal_distribution<float> normal;
    for (size_t i = 0; i < size; ++i) {
        x.data<float>()[i] = x.data<float>()[size + i] = normal(rng);
    }

    // Euler solver with a cosine schedule.
    const auto time = [this](size_t step) {
        return static_cast<float>(1.0 - std::cos(static_cast<double>(step) / m_n_timesteps * 0.5 * M_PI));
    };
    ov::Tensor t(ov::element::f32, {2});
    m_flow_estimator.set_tensor("mask", mask);
    m_flow_estimator.set_tensor("mu", mu);
    m_flow_estimator.set_tensor("spks", spks);
    m_flow_estimator.set_tensor("cond", cond);
    for (size_t step = 0; step < m_n_timesteps; ++step) {
        t.data<float>()[0] = t.data<float>()[1] = time(step);
        m_flow_estimator.set_tensor("x", x);
        m_flow_estimator.set_tensor("t", t);
        m_flow_estimator.infer();
        const float* velocity = m_flow_estimator.get_output_tensor().data<const float>();
        const float delta = time(step + 1) - time(step);
        for (size_t i = 0; i < size; ++i) {
            const float guided = (1.0f + m_cfg_rate) * velocity[i] - m_cfg_rate * velocity[size + i];
            x.data<float>()[i] += delta * guided;
            x.data<float>()[size + i] = x.data<float>()[i];
        }
    }

    const size_t answer_frames = frames - prompt_frames;
    ov::Tensor mel(ov::element::f32, {1, bins, answer_frames});
    for (size_t bin = 0; bin < bins; ++bin) {
        std::copy_n(x.data<float>() + bin * frames + prompt_frames,
                    answer_frames,
                    mel.data<float>() + bin * answer_frames);
    }
    // RandomUniform continues its sequence over the inferences of a compiled model. Compile anew, which is fast for
    // this small model, so that the speech of a request depends only on the request.
    ov::InferRequest hift = utils::singleton_core()
                                .compile_model(m_hift_model, m_hift_device, m_hift_properties)
                                .create_infer_request();
    hift.set_input_tensor(mel);
    hift.infer();
    const ov::Tensor spectrum = hift.get_output_tensor();  // [1, magnitude and phase, frames]

    // Inverse STFT as torch.istft(center=True) with a periodic Hann window.
    const size_t frequency_bins = m_n_fft / 2 + 1;
    OPENVINO_ASSERT(spectrum.get_shape().size() == 3 && spectrum.get_shape()[1] == 2 * frequency_bins,
                    "Unexpected HiFT output shape ",
                    spectrum.get_shape());
    const size_t stft_frames = spectrum.get_shape()[2];
    const float* magnitude = spectrum.data<const float>();
    const float* phase = magnitude + frequency_bins * stft_frames;

    std::vector<float> window(m_n_fft), cosine(m_n_fft), sine(m_n_fft);
    for (size_t i = 0; i < m_n_fft; ++i) {
        const double angle = 2.0 * M_PI * i / m_n_fft;
        cosine[i] = static_cast<float>(std::cos(angle));
        sine[i] = static_cast<float>(std::sin(angle));
        window[i] = static_cast<float>(0.5 - 0.5 * std::cos(angle));
    }
    const size_t length = m_n_fft + m_hop_length * (stft_frames - 1);
    std::vector<float> signal(length, 0.0f), envelope(length, 0.0f);
    std::vector<float> real(frequency_bins), imag(frequency_bins);
    for (size_t frame = 0; frame < stft_frames; ++frame) {
        for (size_t bin = 0; bin < frequency_bins; ++bin) {
            const float amplitude = std::min(magnitude[bin * stft_frames + frame], 1e2f);
            real[bin] = amplitude * std::cos(phase[bin * stft_frames + frame]);
            imag[bin] = amplitude * std::sin(phase[bin * stft_frames + frame]);
        }
        for (size_t i = 0; i < m_n_fft; ++i) {
            float value = real[0] + real[m_n_fft / 2] * (i % 2 ? -1.0f : 1.0f);
            for (size_t bin = 1; bin < m_n_fft / 2; ++bin) {
                const size_t angle = bin * i % m_n_fft;
                value += 2.0f * (real[bin] * cosine[angle] - imag[bin] * sine[angle]);
            }
            signal[frame * m_hop_length + i] += value / m_n_fft * window[i];
            envelope[frame * m_hop_length + i] += window[i] * window[i];
        }
    }
    const size_t trim = m_n_fft / 2;
    const size_t samples = length - 2 * trim;
    ov::Tensor waveform(ov::element::f32, {1, 1, samples});
    for (size_t i = 0; i < samples; ++i) {
        const float value = signal[trim + i] / std::max(envelope[trim + i], 1e-11f);
        waveform.data<float>()[i] = std::max(-m_audio_limit, std::min(m_audio_limit, value));
    }
    return waveform;
}

TalkerResults MiniCPMOSpeechPipeline::generate_speech(const std::vector<int64_t>& full_token_ids,
                                                      const std::vector<ov::Tensor>& hidden_states,
                                                      const OmniSpeechStreamerVariant& speech_streamer,
                                                      const OmniTalkerSpeechConfig& config) {
    const auto start_time = std::chrono::steady_clock::now();
    SpeechStreamerGuard guard(speech_streamer, is_speech_streamer_active(speech_streamer));
    if (!config.return_audio) {
        return build_speech_result({}, start_time);
    }
    validate_config(config);

    std::lock_guard<std::mutex> lock(m_mutex);
    std::mt19937 rng(static_cast<std::mt19937::result_type>(config.rng_seed));
    const auto inputs_embeds = conditioning(full_token_ids, hidden_states);
    if (!inputs_embeds) {
        return build_speech_result({}, start_time);
    }
    const auto codes = generate_codes(*inputs_embeds, config, rng);
    if (codes.empty()) {
        return build_speech_result({}, start_time);
    }
    ov::Tensor waveform = vocode(codes, rng);

    // The vocoder runs on the whole answer, the chunks are cut from the finished waveform.
    if (is_speech_streamer_active(speech_streamer)) {
        const size_t chunk = config.audio_chunk_frames * SAMPLES_PER_HOP_AT_CODE_RATE;
        const size_t samples = waveform.get_size();
        size_t streamed = 0;
        while (streamed < samples) {
            const size_t size = std::min(chunk, samples - streamed);
            ov::Tensor part(ov::element::f32, {1, 1, size});
            std::copy_n(waveform.data<const float>() + streamed, size, part.data<float>());
            streamed += size;
            if (invoke_speech_streamer(speech_streamer, part) != StreamingStatus::RUNNING) {
                break;
            }
        }
        // As for the other talkers, a stopped stream returns only the audio that was streamed.
        if (streamed < samples) {
            ov::Tensor truncated(ov::element::f32, {1, 1, streamed});
            std::copy_n(waveform.data<const float>(), streamed, truncated.data<float>());
            waveform = truncated;
        }
    }
    guard.end();
    return build_speech_result(std::move(waveform), start_time);
}

}  // namespace ov::genai
