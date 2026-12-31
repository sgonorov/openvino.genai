// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <utility>

#include "visual_language/minicpmo/classes.hpp"

using ov::genai::minicpmo_audio_tokens;

namespace {

// Port of MiniCPMOProcessor.audio_processor / MiniCPMO._get_feat_extract_output_lengths for one chunk.
size_t reference_tokens(size_t samples) {
    const size_t mel_frames = (samples + 159) / 160;
    const size_t cnn_frames = (mel_frames - 1) / 2 + 1;
    return (cnn_frames - 5) / 5 + 1;
}

}  // namespace

TEST(MiniCPMOAudioTokens, MatchesReferenceFormulaUpToOneChunk) {
    // 10 mel frames are the shortest input with 5 frames after the convolution.
    for (size_t samples = 9 * 160; samples <= 30 * 16000; samples += 37) {
        ASSERT_EQ(minicpmo_audio_tokens(samples), reference_tokens(samples)) << samples << " samples";
    }
}

TEST(MiniCPMOAudioTokens, KnownDurations) {
    const std::pair<size_t, size_t> durations[] = {{8000, 5}, {16000, 10}, {4 * 16000, 40}, {30 * 16000, 300}};
    for (const auto& [samples, tokens] : durations) {
        EXPECT_EQ(minicpmo_audio_tokens(samples), tokens) << samples << " samples";
    }
}

TEST(MiniCPMOAudioTokens, TooShortAudioHasNone) {
    EXPECT_EQ(minicpmo_audio_tokens(0), 0);
    EXPECT_EQ(minicpmo_audio_tokens(1), 0);
    EXPECT_EQ(minicpmo_audio_tokens(8 * 160), 0);
    EXPECT_EQ(minicpmo_audio_tokens(9 * 160), 1);
}
