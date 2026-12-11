# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""A form of today's page or of YOLO 0.2.7's, posted or saved, as the request's fields, and /configuration's answer."""

from __future__ import annotations

from typing import Any

import pytest
from conftest import PLUGIN_DIR, TRAIN, Ultralytics
from tlc_plugin_sdk.request import RequestProblems, validate_request

from tlc_plugin_yolo.project_store import form_values
from tlc_plugin_yolo.request import YoloRequest

# What today's page posts: its parameters nested, numbers as typed, the detected task, and the preset it came from.
POSTED = {
    "run_name": "first",
    "project_name": "Pets",
    "model_name": "yolov8",
    "mode": "train",
    "task_type": "detection",
    "train_table_url": TRAIN,
    "val_table_url": "",
    "use_latest": False,
    "id": "preset-1",
    "name": "Pets, small",
    "params": {
        "model": "yolo11s-seg.pt",
        "epochs": "2",
        "lr0": "0.02",
        "device": "",
        "extra_args": "",
        "image_embeddings_dim": "3",
        "collection_epoch_start": "",
        "instance_embeddings_dim": "2",
        "ground_truth_instance_embeddings": True,
        "workers": 8,
    },
}


def _values(**changes: Any) -> dict[str, Any]:
    params = changes.pop("params", {})
    return form_values({**POSTED, **changes, "params": {**POSTED["params"], **params}})


def test_the_page_s_form_is_the_request_s_fields() -> None:
    assert _values() == {
        "run": "first",
        "project": "Pets",
        "mode": "train",
        "train_table_url": TRAIN,
        "val_table_url": "",
        "use_latest": False,
        "config_id": "preset-1",
        "model_family": "yolo11",
        "model_size": "small",
        "epochs": "2",
        "lr0": "0.02",
        "device": "",
        "image_embeddings_dim": "3",
        "instance_embeddings_dim": "2",
        "ground_truth_instance_embeddings": True,
        "workers": 8,
    }
    request = validate_request(YoloRequest, _values())
    assert (request.epochs, request.lr0, request.image_embeddings_dim, request.extra_args) == (2, 0.02, 3, {})
    assert request.collection_epoch_start is None


def test_a_checkpoint_s_task_is_the_request_s_only_where_the_labels_showed_none() -> None:
    assert "task" not in _values()
    assert _values(task_type="unknown")["task"] == "segmentation"
    assert _values(task_type="unknown", params={"model": "yolov8n.pt"})["task"] == "detection"


def test_a_0_2_7_checkpoint_or_none_is_a_family_and_a_size() -> None:
    values = _values(params={"model": "yolov5xu.pt"})
    assert (values["model_family"], values["model_size"]) == ("yolov5u", "extra-large")
    # 0.2.7 saved no checkpoint for a table whose task it offered none for: the defaults.
    assert not {"model", "model_family", "model_size"} & set(_values(params={"model": ""}))


def test_what_the_host_or_the_preset_keeps_is_not_a_field() -> None:
    saved = {**POSTED, "created": "2026-10-01T10:00:00", "last_run": None}
    saved["params"] = {**POSTED["params"], "_alias_overrides": {"enabled": True, "overrides": []}}
    assert form_values(saved) == _values()


def test_a_value_the_model_refuses_is_passed_on_for_it_to_refuse() -> None:
    values = _values(params={"epochs": "5000", "model": "yolov9c.pt", "momentum": "0.9"})
    assert (values["epochs"], values["model"], values["momentum"]) == ("5000", "yolov9c.pt", "0.9")
    with pytest.raises(RequestProblems) as refused:
        validate_request(YoloRequest, values)
    assert str(refused.value) == (
        "epochs: Input should be less than or equal to 1000\n"
        "model: Extra inputs are not permitted\n"
        "momentum: Extra inputs are not permitted"
    )


def test_configuration_answers_the_run_body_or_what_to_change(ultralytics: Ultralytics) -> None:
    from tlc_plugin_sdk.harness import PluginHarness

    with PluginHarness.from_manifest(PLUGIN_DIR) as harness:
        answer = harness.post("/configuration", json_body=POSTED)
        refused = harness.post("/configuration", json_body={**POSTED, "params": {"extra_args": "imgsz=1024"}})
    assert answer.status_code == 200, answer.text
    body = answer.json()["params"]
    assert (body["project_name"], body["run_name"], body["config_id"]) == ("Pets", "first", "preset-1")
    assert validate_request(YoloRequest, body) == validate_request(YoloRequest, _values())
    assert refused.status_code == 400
    assert refused.json()["detail"] == "extra_args: Set Image Size in its own field"
