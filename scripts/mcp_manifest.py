# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""Regenerate the import-free tool declaration after changing YOLO settings."""

import json
from pathlib import Path

from tlc_plugin_yolo.configuration import Configuration


def tools() -> dict:
    return {
        "tools": [
            {
                "name": "run",
                "title": "Run Ultralytics YOLO",
                "description": "Train YOLO or collect predictions and metrics on 3LC tables with the Hub settings.",
                "inputSchema": Configuration.model_json_schema(),
                "operation": {"kind": "job", "method": "POST", "path": "/configuration"},
            },
        ]
    }


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "src/tlc_plugin_yolo/mcp-tools.json"
    path.write_text(json.dumps(tools(), indent=2) + "\n")
