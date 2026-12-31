# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Tests for audio input and speech output of MiniCPM-o 4.5 in VLMPipeline and OmniPipeline.

The language model answer is spoken by a separate TTS model and vocoder, which OmniPipeline runs
after the answer is complete. Text and vision of the MiniCPM family are covered by test_vlm_pipeline.py.

Exporting the checkpoint needs transformers 4.51, the minicpmo-utils package and an optimum-intel with
the MiniCPM-o speech export. `model_path` skips with that reason when they are not installed.
"""

from __future__ import annotations

import importlib.util
import shutil
import tempfile
import wave
from pathlib import Path

import numpy as np
import openvino as ov
import openvino_tokenizers
import pytest
import transformers
from huggingface_hub import snapshot_download
from optimum.utils.import_utils import is_transformers_version

import openvino_genai as ov_genai
from utils.atomic_download import AtomicDownloadManager
from utils.constants import get_ov_cache_converted_models_dir
from utils.network import retry_request

pytestmark = pytest.mark.minicpmo

MODEL_ID = "optimum-intel-internal-testing/tiny-random-MiniCPM-o-4_5"
REFERENCE_VOICE = "system_ref_audio.wav"
F32 = {"INFERENCE_PRECISION_HINT": "f32"}
PROMPT = "What do you hear?"
TEXT_TOKENS = 8
# The TTS does not stop before 50 codes, so a smaller budget is used up exactly.
SPEECH_CODES = 12
SAMPLES_PER_CODE = 960  # 24 kHz / 25 codes per second


def _export(target_dir: Path) -> None:
    from optimum.intel import OVModelForMultimodalLM

    model_cached = retry_request(lambda: snapshot_download(MODEL_ID))
    processor = transformers.AutoProcessor.from_pretrained(model_cached, trust_remote_code=True)
    model = OVModelForMultimodalLM.from_pretrained(
        model_cached, export=True, trust_remote_code=True, compile=False, load_in_8bit=False
    )
    ov_tokenizer, ov_detokenizer = openvino_tokenizers.convert_tokenizer(processor.tokenizer, with_detokenizer=True)
    ov.save_model(ov_tokenizer, target_dir / "openvino_tokenizer.xml")
    ov.save_model(ov_detokenizer, target_dir / "openvino_detokenizer.xml")
    # Writing safetensors straight to the CI cache mount fails with EIO, so save locally and copy.
    with tempfile.TemporaryDirectory() as processor_dir:
        processor.save_pretrained(processor_dir)
        shutil.copytree(processor_dir, target_dir, dirs_exist_ok=True)
    model.save_pretrained(target_dir)


def _write_reference_voice(path: Path) -> None:
    """Write a deterministic clip for the voice of the model, which the tiny checkpoint does not ship."""
    samples = np.random.default_rng(0).uniform(-0.3, 0.3, 3 * 16000)
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(16000)
        file.writeframes((samples * 32767).astype(np.int16).tobytes())


@pytest.fixture(scope="module")
def model_path() -> Path:
    if not is_transformers_version("==", "4.51.0") or importlib.util.find_spec("stepaudio2") is None:
        pytest.skip("Exporting MiniCPM-o 4.5 needs transformers==4.51.0 and the minicpmo-utils package")
    model_dir = get_ov_cache_converted_models_dir() / MODEL_ID.replace("/", "_")
    manager = AtomicDownloadManager(model_dir)
    if not manager.is_complete() and not (model_dir / "openvino_language_model.xml").exists():
        manager.execute(_export)
    if not (model_dir / REFERENCE_VOICE).exists():
        _write_reference_voice(model_dir / REFERENCE_VOICE)
    return model_dir


@pytest.fixture(scope="module")
def omni_pipe(model_path: Path) -> ov_genai.OmniPipeline:
    return ov_genai.OmniPipeline(model_path, "CPU", **F32)


@pytest.fixture(scope="module")
def audio() -> ov.Tensor:
    return ov.Tensor(np.random.default_rng(1).uniform(-0.5, 0.5, 2 * 16000).astype(np.float32))


def _text_config(**kwargs) -> ov_genai.GenerationConfig:
    return ov_genai.GenerationConfig(max_new_tokens=TEXT_TOKENS, do_sample=False, ignore_eos=True, **kwargs)


def _speech_config(**kwargs) -> ov_genai.OmniTalkerSpeechConfig:
    config = ov_genai.OmniTalkerSpeechConfig()
    config.return_audio = True
    config.max_new_tokens = SPEECH_CODES
    for name, value in kwargs.items():
        setattr(config, name, value)
    return config


def _speak(pipe: ov_genai.OmniPipeline, audio: ov.Tensor, text_config=None, speech_config=None, **kwargs):
    result = pipe.generate(
        PROMPT,
        audios=[audio],
        text_config=text_config or _text_config(),
        talker_speech_config=speech_config or _speech_config(),
        **kwargs,
    )
    waveforms = result.speech_result.waveforms
    return result.texts[0], waveforms[0].data.reshape(-1).copy() if waveforms else None


class CountingStreamer(ov_genai.OmniSpeechStreamerBase):
    def __init__(self) -> None:
        super().__init__()
        self.chunks: list[np.ndarray] = []
        self.ends = 0

    def write(self, chunk: ov.Tensor) -> ov_genai.StreamingStatus:
        self.chunks.append(chunk.data.reshape(-1).copy())
        return ov_genai.StreamingStatus.RUNNING

    def end(self) -> None:
        self.ends += 1


def test_speech_has_one_chunk_of_samples_per_code_and_follows_the_seed(
    omni_pipe: ov_genai.OmniPipeline, audio: ov.Tensor
) -> None:
    _, first = _speak(omni_pipe, audio)
    _, repeated = _speak(omni_pipe, audio)
    _, other_seed = _speak(omni_pipe, audio, speech_config=_speech_config(rng_seed=7))

    assert first.size == SPEECH_CODES * SAMPLES_PER_CODE
    np.testing.assert_array_equal(first, repeated)
    assert not np.array_equal(first, other_seed)


def test_speech_streamer_gets_the_waveform_and_one_end(omni_pipe: ov_genai.OmniPipeline, audio: ov.Tensor) -> None:
    streamer = CountingStreamer()
    _, waveform = _speak(omni_pipe, audio, speech_config=_speech_config(audio_chunk_frames=5), speech_streamer=streamer)

    assert [chunk.size for chunk in streamer.chunks] == [5 * SAMPLES_PER_CODE] * 2 + [2 * SAMPLES_PER_CODE]
    np.testing.assert_array_equal(np.concatenate(streamer.chunks), waveform)
    assert streamer.ends == 1


def test_stream_text2speech_has_no_effect(omni_pipe: ov_genai.OmniPipeline, audio: ov.Tensor) -> None:
    text, waveform = _speak(omni_pipe, audio)
    streamed_text, streamed_waveform = _speak(omni_pipe, audio, text_config=_text_config(stream_text2speech=True))

    assert streamed_text == text
    np.testing.assert_array_equal(streamed_waveform, waveform)


@pytest.mark.parametrize(
    "field, value",
    [("speaker", "Ethan"), ("cp_top_k", 1), ("cp_temperature", 0.5), ("cp_repetition_penalty", 1.1)],
)
def test_unsupported_speech_fields_are_rejected(
    omni_pipe: ov_genai.OmniPipeline, audio: ov.Tensor, field: str, value: object
) -> None:
    streamer = CountingStreamer()
    with pytest.raises(RuntimeError, match=field.split("_")[0]):
        _speak(omni_pipe, audio, speech_config=_speech_config(**{field: value}), speech_streamer=streamer)
    assert streamer.ends == 1
    assert not streamer.chunks


def test_audio_adds_its_placeholders_to_the_prompt(model_path: Path, audio: ov.Tensor) -> None:
    pipe = ov_genai.VLMPipeline(model_path, "CPU")
    config = _text_config()
    longer = ov.Tensor(np.concatenate([audio.data, audio.data]))
    short_tokens = pipe.generate(PROMPT, audios=[audio], generation_config=config).perf_metrics.get_num_input_tokens()
    long_tokens = pipe.generate(PROMPT, audios=[longer], generation_config=config).perf_metrics.get_num_input_tokens()

    # 2 s are 20 placeholders, 4 s are 40.
    assert long_tokens - short_tokens == 20


def test_models_map_matches_path(model_path: Path, omni_pipe: ov_genai.OmniPipeline, audio: ov.Tensor) -> None:
    models_map = {}
    for xml in model_path.glob("openvino_*_model.xml"):
        name = xml.name.removeprefix("openvino_").removesuffix("_model.xml")
        weights = np.fromfile(xml.with_suffix(".bin"), dtype=np.uint8)
        models_map[name] = (xml.read_text(), ov.Tensor(weights))
    vlm = ov_genai.VLMPipeline(models_map, ov_genai.Tokenizer(model_path), model_path, "CPU", **F32)
    talker = ov_genai.Talker(models_map, ov_genai.OmniTalkerSpeechConfig(), model_path, {}, **F32)

    text, waveform = _speak(ov_genai.OmniPipeline(vlm, talker), audio)
    expected_text, expected_waveform = _speak(omni_pipe, audio)

    assert text == expected_text
    np.testing.assert_array_equal(waveform, expected_waveform)


def test_audio_answer_matches_optimum(model_path: Path, omni_pipe: ov_genai.OmniPipeline, audio: ov.Tensor) -> None:
    from optimum.intel import OVModelForMultimodalLM

    processor = transformers.AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = OVModelForMultimodalLM.from_pretrained(model_path, trust_remote_code=True, ov_config=F32)
    inputs = model.preprocess_inputs(text=PROMPT, audio=audio.data, processor=processor)
    output = model.generate(**inputs, max_new_tokens=TEXT_TOKENS, min_new_tokens=TEXT_TOKENS, do_sample=False)
    expected = processor.tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

    # optimum-intel formats the prompt for a spoken reply, as OmniPipeline does with return_audio.
    text, _ = _speak(omni_pipe, audio)

    assert text == expected
