// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#ifdef _WIN32
#    define _USE_MATH_DEFINES
#endif

#include "visual_language/minicpmo/voice_features.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>

#include "audio_processing/kaldi_fbank.hpp"
#include "openvino/core/except.hpp"
#include "whisper/feature_extractor.hpp"

namespace ov::genai::minicpmo {

namespace {

constexpr size_t SAMPLING_RATE = 16000;

// The mel spectrogram of the flow matching model, see stepaudio2 `mel_spectrogram`.
constexpr size_t MEL_N_FFT = 1920;
constexpr size_t MEL_HOP = 480;
constexpr size_t MEL_BINS = 80;
constexpr size_t MEL_SAMPLING_RATE = 24000;
constexpr float MEL_MAX_FREQUENCY = 8000.0f;

uint32_t read_le(const char* data, size_t bytes) {
    uint32_t value = 0;
    for (size_t i = 0; i < bytes; ++i) {
        value |= static_cast<uint32_t>(static_cast<unsigned char>(data[i])) << (8 * i);
    }
    return value;
}

ov::Tensor mel_spectrogram_24k(const std::vector<float>& audio) {
    constexpr size_t padding = (MEL_N_FFT - MEL_HOP) / 2;
    OPENVINO_ASSERT(audio.size() > padding, "The reference voice audio is too short.");
    std::vector<float> padded(audio.size() + 2 * padding);
    for (size_t i = 0; i < padding; ++i) {
        padded[i] = audio[padding - i];
        padded[padded.size() - 1 - i] = audio[audio.size() - 1 - (padding - i)];
    }
    std::copy(audio.begin(), audio.end(), padded.begin() + padding);

    const auto filters = mel_filter_bank(MEL_N_FFT / 2 + 1, MEL_BINS, MEL_SAMPLING_RATE, 0.0f, MEL_MAX_FREQUENCY);
    // Frequencies above the last filter are not needed.
    const size_t used_bins = static_cast<size_t>(MEL_MAX_FREQUENCY * MEL_N_FFT / MEL_SAMPLING_RATE) + 1;

    std::vector<float> window(MEL_N_FFT), cosine(MEL_N_FFT), sine(MEL_N_FFT);
    for (size_t i = 0; i < MEL_N_FFT; ++i) {
        const double angle = 2.0 * M_PI * i / MEL_N_FFT;
        cosine[i] = static_cast<float>(std::cos(angle));
        sine[i] = static_cast<float>(std::sin(angle));
        window[i] = static_cast<float>(0.5 - 0.5 * std::cos(angle));
    }

    const size_t frames = 1 + (padded.size() - MEL_N_FFT) / MEL_HOP;
    ov::Tensor mel(ov::element::f32, {1, frames, MEL_BINS});
    float* mel_data = mel.data<float>();
    std::vector<float> windowed(MEL_N_FFT), magnitude(used_bins);
    for (size_t frame = 0; frame < frames; ++frame) {
        for (size_t i = 0; i < MEL_N_FFT; ++i) {
            windowed[i] = padded[frame * MEL_HOP + i] * window[i];
        }
        for (size_t bin = 0; bin < used_bins; ++bin) {
            float real = 0.0f, imag = 0.0f;
            for (size_t i = 0, phase = 0; i < MEL_N_FFT; ++i) {
                real += windowed[i] * cosine[phase];
                imag += windowed[i] * sine[phase];
                phase += bin;
                if (phase >= MEL_N_FFT) {
                    phase -= MEL_N_FFT;
                }
            }
            magnitude[bin] = std::sqrt(real * real + imag * imag + 1e-9f);
        }
        for (size_t band = 0; band < MEL_BINS; ++band) {
            float energy = 0.0f;
            for (size_t bin = 0; bin < used_bins; ++bin) {
                energy += magnitude[bin] * filters[bin][band];
            }
            mel_data[frame * MEL_BINS + band] = std::log(std::max(energy, 1e-5f));
        }
    }
    return mel;
}

}  // namespace

std::vector<float> read_voice_wav(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    OPENVINO_ASSERT(stream.is_open(), "Failed to open the reference voice ", path);
    const std::string file{std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
    OPENVINO_ASSERT(file.size() > 12 && file.compare(0, 4, "RIFF") == 0 && file.compare(8, 4, "WAVE") == 0,
                    path,
                    " is not a WAV file");

    uint32_t format = 0, channels = 0, sampling_rate = 0, bits = 0;
    for (size_t offset = 12; offset + 8 <= file.size();) {
        const std::string id = file.substr(offset, 4);
        const size_t size = read_le(file.data() + offset + 4, 4);
        const size_t begin = offset + 8;
        if (id == "fmt " && size >= 16 && begin + 16 <= file.size()) {
            format = read_le(file.data() + begin, 2);
            channels = read_le(file.data() + begin + 2, 2);
            sampling_rate = read_le(file.data() + begin + 4, 4);
            bits = read_le(file.data() + begin + 14, 2);
        } else if (id == "data") {
            const bool pcm16 = format == 1 && bits == 16;
            const bool float32 = format == 3 && bits == 32;
            OPENVINO_ASSERT((pcm16 || float32) && channels > 0 && sampling_rate == SAMPLING_RATE,
                            "The reference voice must be a 16 kHz PCM16 or float32 WAV file, got format ",
                            format,
                            ", ",
                            bits,
                            " bits, ",
                            sampling_rate,
                            " Hz: ",
                            path);
            const size_t sample_bytes = bits / 8;
            const size_t frames = std::min(size, file.size() - begin) / (sample_bytes * channels);
            std::vector<float> audio(frames, 0.0f);
            const char* data = file.data() + begin;
            for (size_t i = 0; i < frames * channels; ++i) {
                float sample = 0.0f;
                if (pcm16) {
                    sample = static_cast<int16_t>(read_le(data + i * sample_bytes, 2)) / 32768.0f;
                } else {
                    const uint32_t raw = read_le(data + i * sample_bytes, 4);
                    std::memcpy(&sample, &raw, sizeof(sample));
                }
                audio[i / channels] += sample / channels;
            }
            return audio;
        }
        offset = begin + size + size % 2;
    }
    OPENVINO_THROW("The reference voice has no audio data: ", path);
}

std::vector<float> resample_16k_to_24k(const std::vector<float>& audio) {
    // 16000 : 24000 reduces to 2 : 3. Parameters are the torchaudio defaults.
    constexpr int orig = 2, target = 3;
    constexpr double filter_width = 6.0, rolloff = 0.99;
    const double base = std::min(orig, target) * rolloff;
    const int width = static_cast<int>(std::ceil(filter_width * orig / base));
    const int kernel_size = 2 * width + orig;

    std::vector<std::vector<float>> kernels(target, std::vector<float>(kernel_size));
    for (int phase = 0; phase < target; ++phase) {
        for (int i = 0; i < kernel_size; ++i) {
            double t = (static_cast<double>(i - width) / orig - static_cast<double>(phase) / target) * base;
            t = std::max(-filter_width, std::min(filter_width, t));
            const double window = std::pow(std::cos(t * M_PI / filter_width / 2), 2);
            t *= M_PI;
            const double sinc = t == 0.0 ? 1.0 : std::sin(t) / t;
            kernels[phase][i] = static_cast<float>(sinc * window * base / orig);
        }
    }

    const size_t length = (target * audio.size() + orig - 1) / orig;
    std::vector<float> resampled(length);
    for (size_t i = 0; i < length; ++i) {
        const auto& kernel = kernels[i % target];
        const int64_t first = static_cast<int64_t>(i / target * orig) - width;
        float value = 0.0f;
        for (int j = 0; j < kernel_size; ++j) {
            const int64_t index = first + j;
            if (index >= 0 && index < static_cast<int64_t>(audio.size())) {
                value += audio[index] * kernel[j];
            }
        }
        resampled[i] = value;
    }
    return resampled;
}

VoiceFeatures extract_voice_features(const std::vector<float>& audio_16k) {
    namespace fbank = audio_processing::kaldi_fbank;
    OPENVINO_ASSERT(audio_16k.size() >= SAMPLING_RATE, "The reference voice must be at least 1 second long.");
    VoiceFeatures features;

    // s3tokenizer.log_mel_spectrogram() is the Whisper feature extraction with 128 mel bins.
    WhisperFeatureExtractor extractor(128, SAMPLING_RATE, fbank::FRAME_LENGTH, fbank::FRAME_SHIFT);
    const WhisperFeatures log_mel = extractor.extract(audio_16k, false);
    features.log_mel = ov::Tensor(ov::element::f32, {1, log_mel.feature_size, log_mel.n_frames});
    std::copy(log_mel.data.begin(), log_mel.data.end(), features.log_mel.data<float>());

    // torchaudio.compliance.kaldi.fbank() with cepstral mean normalization, which also removes the input scale.
    const size_t frames = 1 + (audio_16k.size() - fbank::FRAME_LENGTH) / fbank::FRAME_SHIFT;
    features.fbank = ov::Tensor(ov::element::f32, {1, frames, fbank::MEL_BINS});
    float* fbank_data = features.fbank.data<float>();
    fbank::compute_fbank(audio_16k.data(), frames, fbank::FRAME_LENGTH, 0.0f, fbank_data, fbank::Window::POVEY);
    for (size_t bin = 0; bin < fbank::MEL_BINS; ++bin) {
        double mean = 0.0;
        for (size_t frame = 0; frame < frames; ++frame) {
            mean += fbank_data[frame * fbank::MEL_BINS + bin];
        }
        mean /= frames;
        for (size_t frame = 0; frame < frames; ++frame) {
            fbank_data[frame * fbank::MEL_BINS + bin] -= static_cast<float>(mean);
        }
    }

    features.mel = mel_spectrogram_24k(resample_16k_to_24k(audio_16k));
    return features;
}

}  // namespace ov::genai::minicpmo
