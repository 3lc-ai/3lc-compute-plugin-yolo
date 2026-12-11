# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""A preset any YOLO version saved, as the request's fields: what the preset bar lists, and what a save stores."""

from __future__ import annotations

import json
from typing import Any

import pytest
from conftest import CLASSES, PAGE_BODY, PLUGIN_DIR, TRAIN, VAL, Ultralytics
from tlc_plugin_sdk.harness import PluginHarness
from tlc_plugin_sdk.request import RequestProblems, validate_request

from tlc_plugin_yolo.project_store import ProjectStore, TrainingProject, form_values
from tlc_plugin_yolo.request import YoloRequest

# A preset YOLO 0.2.7 saved: the form nested, its numbers as text, its one model and the task it detected, a YOLOv5u
# checkpoint, and the host's alias overrides inside the parameters.
OLD = {
    "id": "6f1d8c1e-0d0f-4d55-9a4e-3f2b8b0a7c11",
    "name": "2026-10-01 yolov5su detection",
    "run_name": "",
    "project_name": "Pets",
    "model_name": "yolov8",
    "task_type": "detection",
    "train_table_url": TRAIN,
    "val_table_url": "",
    "use_latest": False,
    "mode": "train",
    "params": {
        "model": "yolov5su.pt",
        "epochs": "1",
        "batch": "16",
        "imgsz": "640",
        "lr0": "0.01",
        "device": "",
        "extra_args": "",
        "image_embeddings_dim": "2",
        "collection_epoch_start": "",
        "sampling_weights": False,
        "ground_truth_instance_embeddings": True,
        "_alias_overrides": {"enabled": True, "overrides": [{"token": "<DATA>", "path": "/data/pets"}]},
    },
    "created": "2026-10-01T10:00:00+00:00",
    "last_run": None,
}
# A preset the page before this one saved: the same nesting, with its checkpoint, workers and copy fields.
MCP2 = {
    **OLD,
    "id": "mcp2",
    "name": "Pets, segments",
    "run_name": "first",
    "params": {
        "model": "yolo11s-seg.pt",
        "epochs": "2",
        "pretrained_model_url": "",
        "copy_model_to_run": False,
        "workers": 4,
        "instance_embeddings_dim": "3",
        "collect_loss": True,
    },
}
# A preset saved from this page: the form's values, as the page holds them, under `request`.
FLAT = {
    "id": "flat",
    "name": "Breeds",
    "request": {
        **{key: value for key, value in PAGE_BODY.items() if key not in ("config_id", "project_name", "run_name")},
        "train_table_url": CLASSES,
        "val_table_url": "",
        "epochs": 7,
        "extra_args": "cos_lr=True",
    },
    "created": "2026-12-01T10:00:00+00:00",
    "last_run": None,
}


def _old(**params: Any) -> dict[str, Any]:
    return {**OLD, "params": {**OLD["params"], **params}}


def test_a_0_2_7_preset_is_the_requests_fields_with_its_numbers_as_it_saved_them() -> None:
    assert form_values(OLD) == {
        "run": "",
        "project": "Pets",
        "train_table_url": TRAIN,
        "val_table_url": "",
        "use_latest": False,
        "mode": "train",
        "model_family": "yolov5u",
        "model_size": "small",
        "epochs": "1",
        "batch": "16",
        "imgsz": "640",
        "lr0": "0.01",
        "device": "",
        "extra_args": "",
        "image_embeddings_dim": "2",
        "sampling_weights": False,
        "ground_truth_instance_embeddings": True,
    }
    request = validate_request(YoloRequest, form_values(OLD))
    assert (request.epochs, request.lr0, request.image_embeddings_dim, request.extra_args) == (1, 0.01, 2, {})
    assert request.collection_epoch_start is None


def test_a_0_2_7_preset_without_a_checkpoint_takes_the_default_family_and_size() -> None:
    # 0.2.7 saved no checkpoint for a table whose task it offered none for.
    assert not {"model", "model_family", "model_size"} & set(form_values(_old(model="")))


def test_a_checkpoint_s_task_is_the_requests_only_where_the_labels_showed_none() -> None:
    assert "task" not in form_values(_old(model="yolov8n-cls.pt"))
    unknown = form_values({**_old(model="yolov8n-cls.pt"), "task_type": "unknown"})
    assert (unknown["model_family"], unknown["model_size"], unknown["task"]) == ("yolov8", "nano", "classification")


def test_a_value_out_of_bounds_is_passed_on_for_the_check_to_refuse() -> None:
    values = form_values(_old(epochs="5000", model="yolov9c.pt", momentum="0.9"))
    assert (values["epochs"], values["model"], values["momentum"]) == ("5000", "yolov9c.pt", "0.9")
    with pytest.raises(RequestProblems) as refused:
        validate_request(YoloRequest, values)
    assert str(refused.value) == (
        "epochs: Input should be less than or equal to 1000\n"
        "model: Extra inputs are not permitted\n"
        "momentum: Extra inputs are not permitted"
    )


def test_a_preset_the_page_before_this_one_saved_is_the_requests_fields() -> None:
    values = form_values(MCP2)
    assert {key: values[key] for key in ("run", "model_family", "model_size", "workers", "copy_model_to_run")} == {
        "run": "first",
        "model_family": "yolo11",
        "model_size": "small",
        "workers": 4,
        "copy_model_to_run": False,
    }
    request = validate_request(YoloRequest, values)
    assert (request.instance_embeddings_dim, request.collect_loss, request.pretrained_model_url) == (3, True, "")


def test_a_preset_saved_from_this_page_is_its_request() -> None:
    assert form_values(FLAT) == FLAT["request"]
    request = validate_request(YoloRequest, form_values(FLAT))
    assert (request.train_table_url, request.epochs, request.extra_args) == (CLASSES, 7, {"cos_lr": True})


def test_the_list_answers_each_preset_flat_and_a_save_stores_the_request(ultralytics: Ultralytics) -> None:
    store = ultralytics.home / ".3lc-training" / "projects"
    store.mkdir(parents=True, exist_ok=True)
    for preset in (OLD, MCP2, FLAT):
        (store / f"{preset['id']}.json").write_text(json.dumps(preset))
    # What the preset bar posts: the form's values without the preset and the host's copies, with the preset's own.
    values = {**FLAT["request"], "train_table_url": TRAIN, "val_table_url": VAL}
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness:
        saved = harness.post("/projects", json_body={**values, "id": "", "name": "Pets, val"}).json()
        listed = {preset["id"]: preset for preset in harness.get("/projects").json()}

    new = {"id": saved["id"], "name": "Pets, val", "created": saved["created"], "last_run": None}
    assert json.loads((store / f"{saved['id']}.json").read_text()) == {**new, "request": values}
    assert list(listed) == [saved["id"], FLAT["id"], OLD["id"], MCP2["id"]], "newest first"
    ids = ("id", "name", "created", "last_run")
    assert listed[OLD["id"]] == {**{key: OLD[key] for key in ids}, **form_values(OLD)}
    assert listed[FLAT["id"]] == {**{key: FLAT[key] for key in ids}, **FLAT["request"]}
    assert listed[saved["id"]] == {**new, **values}


def test_a_preset_id_names_a_file_in_the_store_and_nowhere_else(ultralytics: Ultralytics) -> None:
    store = ultralytics.home / ".3lc-training" / "projects"
    outside = ultralytics.home / ".3lc-training" / "escaped.json"
    outside.parent.mkdir(parents=True, exist_ok=True)
    outside.write_text(json.dumps({**FLAT, "id": "../escaped"}))
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness:
        refused = harness.post("/projects", json_body={**FLAT["request"], "id": "../escaped", "name": "x"})
    assert refused.status_code == 400
    presets = ProjectStore()
    assert presets.get_project("../escaped") is None
    assert presets.delete_project("../escaped") is False
    presets.update_last_run("../escaped")
    assert json.loads(outside.read_text()) == {**FLAT, "id": "../escaped"}, "neither read, written nor deleted"
    assert not list(store.glob("*.json"))


def test_a_run_stamps_a_0_2_7_preset_and_leaves_its_file_as_0_2_7_wrote_it(ultralytics: Ultralytics) -> None:
    store = ultralytics.home / ".3lc-training" / "projects"
    store.mkdir(parents=True, exist_ok=True)
    (store / f"{OLD['id']}.json").write_text(json.dumps(OLD))
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness:
        body = {**form_values(OLD), "config_id": OLD["id"], "project_root_url": "s3://bucket/root"}
        assert harness.run_job(body)[-1]["event"] == "done"
    stamped = json.loads((store / f"{OLD['id']}.json").read_text())
    assert stamped.pop("last_run")
    assert stamped == {key: value for key, value in OLD.items() if key != "last_run"}
    assert TrainingProject.from_dict(stamped).request == form_values(OLD)
