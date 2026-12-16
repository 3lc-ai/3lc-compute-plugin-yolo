# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""What a run reads is declared in the manifest, and the Hub — not the fragment — asks where it is."""

from __future__ import annotations

import tomllib
from pathlib import Path

from tlc_plugin_yolo.request import YoloRequest

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "tlc_plugin_yolo"


def test_the_manifests_run_body_keys_are_the_requests_fields() -> None:
    runtime = tomllib.loads((PACKAGE / "plugin.toml").read_text(encoding="utf-8"))["runtime"]
    fields = YoloRequest.model_fields
    assert runtime["data_inputs"] == ["train_table_url", "val_table_url", "pretrained_model_url"]
    assert all(fields[key].annotation is str for key in runtime["data_inputs"])
    # Compute resizes copied images to the size field's value when it is an integer, and only for fixed revisions.
    assert fields[runtime["image_resize_size_field"]].annotation is int
    assert fields[runtime["image_resize_requires_fixed_tables_field"]].annotation is bool
    assert "data_outputs" not in runtime
    # Required copying is independent of optional resizing, including on the local host.
    assert runtime["requires_local_table_data"] is True


def test_fragment_has_no_alias_override_card() -> None:
    from tlc_plugin_yolo import YoloPlugin

    html = YoloPlugin().get_ui_fragment()
    for gone in ("_tlcFetchAndPopulateOverrides", "_tlcGetAliasOverrides", "alias-override-area"):
        assert gone not in html
    assert "_alias_overrides" not in (PACKAGE / "ui.html").read_text(encoding="utf-8")
