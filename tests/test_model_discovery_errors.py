# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""A job on a worker whose trainer does not load says why, and what to do about it."""

from __future__ import annotations

import sys

import pytest
from conftest import Ultralytics
from tlc_plugin_sdk.request import RequestProblems

from tlc_plugin_yolo import models


def test_a_trainer_that_does_not_load_is_refused_with_why_and_what_to_do(
    ultralytics: Ultralytics, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delitem(sys.modules, "tlc_plugin_yolo.models.yolo")
    monkeypatch.delattr(models, "yolo")
    with monkeypatch.context() as broken:
        # The integration does not import on this worker.
        broken.setitem(sys.modules, "tlc_ultralytics", None)
        with pytest.raises(RequestProblems) as refused:
            models.load_trainer()
    (problem,) = refused.value.problems
    assert problem["field"] == ""
    assert problem["message"] == (
        "YOLO can't be loaded on this worker (ModuleNotFoundError: import of tlc_ultralytics halted; None in "
        "sys.modules). The [yolo] extra is not installed in this plugin's environment: reinstall the plugin with it."
    )
    # A cause that has gone away is not held against the worker.
    assert models.load_trainer() is not None


def test_a_refused_api_key_names_the_node_environment() -> None:
    error = "RuntimeError: API key error: AccountService at https://api.3lc.ai/account rejected key (HTTP 403)."
    sentence = models.discovery_failure(error)
    assert sentence.startswith(f"YOLO can't be loaded on this worker ({error}). The worker's 3LC API key was refused")
    assert "TLC_RUNTIME_CONFIG" in sentence


def test_unwritable_root_gets_its_own_hint() -> None:
    hint = models.discovery_hint("PermissionError: The 3LC root URL is not writable: s3://3lc-projects.")
    assert "project root" in hint and "node environment" in hint


def test_a_failure_without_a_hint_points_at_the_log() -> None:
    assert models.discovery_failure("OSError: disk full") == (
        "YOLO can't be loaded on this worker (OSError: disk full). See the Compute Service's log."
    )
