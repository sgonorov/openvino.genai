# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from whowhatbench import wwb
from whowhatbench.inputs_preprocessors import MiniCPMOInputsPreprocessor


@pytest.mark.parametrize("split", [None, "test"])
def test_load_prompts_default_split(monkeypatch, split):
    load_dataset = Mock(return_value={"text": ["question"]})
    monkeypatch.setattr(wwb, "load_dataset", load_dataset)
    args = Namespace(dataset="org/dataset", split=split, dataset_field="text")

    assert wwb.load_prompts(args) == {"prompts": ["question"]}
    load_dataset.assert_called_once_with(path="org/dataset", name=None, split=split or "validation")


@pytest.mark.parametrize(
    "model_type,automatic_crop",
    [("minicpmv", True), ("minicpmo", True), ("minicpmv4_6", False), ("minicpm_ocr", False)],
)
def test_minicpm_automatic_crop(model_type, automatic_crop):
    assert wwb.is_model_with_automatic_crop(SimpleNamespace(model_type=model_type)) is automatic_crop


@pytest.mark.parametrize(
    "version,expected_tags",
    [
        (None, "(<image>./</image>)(<image>./</image>)\n"),
        (2.6, "(<image>./</image>)(<image>./</image>)\n"),
        ("4.5", "<image>./</image>\n<image>./</image>\n"),
        (4.5, "<image>./</image>\n<image>./</image>\n"),
    ],
)
def test_minicpmo_image_tags_depend_on_model_version(version, expected_tags):
    processor = Mock()
    processor.tokenizer.apply_chat_template.return_value = "prompt"
    processor.return_value = {}

    MiniCPMOInputsPreprocessor().preprocess_inputs(
        "question", [Mock(), Mock()], processor, config=SimpleNamespace(version=version)
    )

    messages = processor.tokenizer.apply_chat_template.call_args.args[0]
    assert messages == [{"role": "user", "content": expected_tags + "question"}]
