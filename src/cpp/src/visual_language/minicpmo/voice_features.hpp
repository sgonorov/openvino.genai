// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <vector>

#include "openvino/runtime/tensor.hpp"

namespace ov::genai::minicpmo {

/// @brief Inputs of the models which describe the voice to clone, computed as in stepaudio2.Token2wav.
struct VoiceFeatures {
    ov::Tensor log_mel;  // [1, 128, frames] of the 16 kHz audio, input of speech_code_encoder
    ov::Tensor fbank;    // [1, frames, 80] mean normalized Kaldi filter banks, input of speaker_encoder
    ov::Tensor mel;      // [1, frames, 80] of the audio resampled to 24 kHz, condition of the flow matching
};

/// @brief Read a 16 kHz PCM16 or float32 WAV file, channels are averaged.
std::vector<float> read_voice_wav(const std::filesystem::path& path);

/// @brief torchaudio.functional.resample() from 16 kHz to 24 kHz with its default windowed sinc filter.
std::vector<float> resample_16k_to_24k(const std::vector<float>& audio);

VoiceFeatures extract_voice_features(const std::vector<float>& audio_16k);

}  // namespace ov::genai::minicpmo
