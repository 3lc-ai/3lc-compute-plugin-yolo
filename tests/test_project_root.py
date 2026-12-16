# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""The run goes under the project root the job carries, and under the worker's own when it carries none."""

from __future__ import annotations

import pytest

pytest.importorskip("tlc_plugin_sdk.page_harness")

from conftest import PLUGIN_DIR, TRAIN, Ultralytics
from tlc_plugin_sdk.harness import PluginHarness


@pytest.mark.parametrize("root", ["s3://bucket/root", ""])
def test_the_run_gets_the_jobs_root(ultralytics: Ultralytics, root: str) -> None:
    body = {"train_table_url": TRAIN, "epochs": 1, **({"project_root_url": root} if root else {})}
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness:
        assert harness.run_job(body)[-1]["event"] == "done"
    (settings,) = ultralytics.settings
    assert settings.get("root_url") == (root or None)
