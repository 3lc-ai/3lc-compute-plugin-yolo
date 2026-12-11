# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""The page in a browser, on the packaged runtime: what it shows for a detection and a classification table, and
what it posts to /configuration and starts when Start is pressed."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("tlc_plugin_sdk.page_harness")

from conftest import CLASSES, PLUGIN_DIR, TRAIN, VAL, Ultralytics
from tlc_plugin_sdk.harness import PluginHarness
from tlc_plugin_sdk.page_harness import PluginPage, open_page

from tlc_plugin_yolo import routes

START = "Start Ultralytics YOLO Training"
# The model's settings as the page draws them, before a person edits one: numbers as typed, checkboxes as booleans.
DRAWN = {
    "model": "yolov8n.pt",
    "epochs": "50",
    "batch": "16",
    "imgsz": "640",
    "lr0": "0.01",
    "lrf": "0.01",
    "optimizer": "auto",
    "patience": "50",
    "device": "",
    "extra_args": "",
    "image_embeddings_dim": "2",
    "image_embeddings_reducer": "umap",
    "conf_thres": "0.1",
    "max_det": "300",
    "collection_epoch_start": "",
    "collection_epoch_interval": "1",
    "instance_embeddings_dim": "2",
    "instance_embeddings_reducer": "umap",
    "collect_loss": False,
    "sampling_weights": False,
    "exclude_zero_weight_training": False,
    "exclude_zero_weight_collection": False,
    "collection_disable": False,
    "collection_val_only": False,
    "ground_truth_instance_embeddings": True,
    "copy_model_to_run": True,
    "workers": 8,
}
# The same settings in the body /configuration answers, which Start sends to /run.
STARTED = {
    "pretrained_model_url": "",
    "copy_model_to_run": True,
    "workers": 8,
    "model": "yolov8n.pt",
    "epochs": 50,
    "batch": 16,
    "imgsz": 640,
    "lr0": 0.01,
    "lrf": 0.01,
    "optimizer": "auto",
    "patience": 50,
    "device": "",
    "extra_args": "",
    "image_embeddings_dim": "2",
    "image_embeddings_reducer": "umap",
    "conf_thres": 0.1,
    "max_det": 300,
    "collect_loss": False,
    "sampling_weights": False,
    "exclude_zero_weight_training": False,
    "exclude_zero_weight_collection": False,
    "collection_disable": False,
    "collection_val_only": False,
    "collection_epoch_start": "",
    "collection_epoch_interval": 1,
    "instance_embeddings_dim": 2,
    "instance_embeddings_reducer": "umap",
    "ground_truth_instance_embeddings": True,
}
SHOWN = """() => ({
  task: document.getElementById('tr-task-badge').textContent,
  detail: document.getElementById('tr-task-detail').textContent,
  model: document.getElementById('tr-model-select').value,
  checkpoints: [...document.querySelectorAll('[data-param-id=model] option')].map(option => option.value),
  fields: [...document.querySelectorAll('#tr-3lc-settings [data-param-id]')].map(field => field.dataset.paramId),
  notes: [...document.querySelectorAll('#tr-3lc-settings .form-help')].map(note => note.textContent)
    .filter(text => text.startsWith('Not available')),
  project: document.getElementById('tr-3lc-project').value,
  start: [document.getElementById('tr-train-btn').disabled, document.getElementById('tr-train-btn').textContent,
    document.getElementById('tr-train-why').textContent],
})"""
INSTANCE_FIELDS = ["instance_embeddings_dim", "instance_embeddings_reducer", "ground_truth_instance_embeddings"]


@pytest.fixture
def page(ultralytics: Ultralytics, monkeypatch: pytest.MonkeyPatch) -> Any:
    # /detect-task and /configuration ask the plugin's detection, which reads the table's labels.
    monkeypatch.setattr(routes, "detect_task", ultralytics.detect_task)
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness, open_page(harness) as opened:
        opened.frame.wait_for_function("() => document.getElementById('tr-model-select').value === 'yolov8'")
        yield opened
        assert opened.errors == []


def _shown(page: PluginPage) -> dict[str, Any]:
    shown: dict[str, Any] = page.frame.evaluate(SHOWN)
    return shown


def _choose(page: PluginPage, url: str, task: str) -> None:
    """Choose the train table, and wait until the page has read it and drawn the task's checkpoints."""
    page.set("#tr-train-url", url)
    page.frame.wait_for_function(
        """task => document.getElementById('tr-task-badge').textContent === task
          && !document.getElementById('tr-train-btn').disabled
          && document.querySelectorAll('[data-param-id=model] option').length === 10""",
        arg=task,
    )


def _start(page: PluginPage) -> tuple[dict[str, Any], dict[str, Any]]:
    """Press Start; return the form it posted to /configuration and the body of the job it started."""
    page.frame.click("#tr-train-btn")
    page.frame.wait_for_function("() => document.getElementById('tr-log').textContent.includes('job submitted')")
    (started,) = page.started()
    asked = [body for _, path, body in page.requests if path in ("/configuration", "/run")]
    configured = asked[asked.index(started) - 1]
    return configured, started


def test_before_a_train_table_start_says_what_it_needs(page: PluginPage) -> None:
    shown = _shown(page)
    assert (shown["task"], shown["model"]) == ("--", "yolov8")
    assert shown["start"] == [True, START, f"Choose a train table to enable {START}."]
    assert page.started() == []


def test_a_detection_table_shows_its_task_and_the_detection_checkpoints(page: PluginPage) -> None:
    _choose(page, TRAIN, "detection")
    shown = _shown(page)
    assert (shown["task"], shown["detail"], shown["project"]) == ("detection", "", "Pets")
    assert shown["checkpoints"] == [f"{family}{size}.pt" for family in ("yolov8", "yolo11") for size in "nsmlx"]
    assert set(INSTANCE_FIELDS) <= set(shown["fields"])
    assert shown["notes"] == []
    assert shown["start"] == [False, START, ""]


def test_a_classification_table_shows_classification_checkpoints_and_what_it_cannot_collect(
    page: PluginPage,
) -> None:
    _choose(page, CLASSES, "classification")
    shown = _shown(page)
    assert shown["task"] == "classification"
    assert shown["checkpoints"] == [f"{family}{size}-cls.pt" for family in ("yolov8", "yolo11") for size in "nsmlx"]
    assert not set(INSTANCE_FIELDS) & set(shown["fields"])
    assert shown["notes"] == [
        "Not available for the classification task: "
        "Instance Embeddings Dim, Instance Embeddings Reducer, GT Instance Embeddings."
    ]


@pytest.mark.parametrize("mode", ["train", "collect"])
def test_start_posts_the_form_to_configuration_and_starts_its_answer(page: PluginPage, mode: str) -> None:
    _choose(page, TRAIN, "detection")
    page.set("#tr-val-url", VAL)
    page.set("#tr-run-name", "first")
    if mode == "collect":
        page.frame.click("#tr-mode-collect")
        assert _shown(page)["start"] == [False, "Start Collection", ""]

    configured, started = _start(page)
    form = {
        "run_name": "first",
        "project_name": "Pets",
        "model_name": "yolov8",
        "mode": mode,
        "task_type": "detection",
        "train_table_url": TRAIN,
        "val_table_url": VAL,
        "use_latest": False,
        "id": "",
        "name": "",
    }
    # Collect hides the train-only fields, and still sends them.
    assert configured == {**form, "params": DRAWN}
    assert started == {
        "project_config": {**form, "params": STARTED},
        "project_id": "",
        "project_name": "Pets",
        "image_resize_max_edge": 640,
    }


def test_a_pretrained_path_rides_in_the_settings(page: PluginPage) -> None:
    _choose(page, TRAIN, "detection")
    page.set("#tr-pretrained-url", "/models/pets/best.pt")

    configured, started = _start(page)
    assert configured["params"] == {**DRAWN, "pretrained_model_url": "/models/pets/best.pt"}
    assert started["project_config"]["params"] == {**STARTED, "pretrained_model_url": "/models/pets/best.pt"}
