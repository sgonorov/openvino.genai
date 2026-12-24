# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native genai-cli exporter of MiniCPM-o image-text-to-text models; the export is implemented in export.py."""

from openvino_genai._cli.exporters.minicpmo.export import MiniCPMOExporter

__all__ = ["MiniCPMOExporter"]
