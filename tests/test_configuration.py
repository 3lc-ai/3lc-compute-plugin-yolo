# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""The Hub and MCP offer the same settings and submit the same native job."""

import json
from pathlib import Path

import pytest
from litestar import Litestar
from litestar.testing import TestClient

from tlc_plugin_yolo import YoloPlugin, routes
from tlc_plugin_yolo.configuration import Configuration, FileSettings
from tlc_plugin_yolo.fields import TASKS, model_fields

PACKAGE = Path(routes.__file__).parent


@pytest.fixture
def client():
    with TestClient(Litestar(route_handlers=routes.get_route_handlers())) as app:
        yield app


def test_installed_manifest_matches_the_entire_editable_form():
    (tool,) = json.loads((PACKAGE / "mcp-tools.json").read_text())["tools"]
    assert tool["inputSchema"] == Configuration.model_json_schema()
    assert tool["operation"] == {"kind": "job", "method": "POST", "path": "/configuration"}
    props = tool["inputSchema"]["$defs"]["Parameters"]["properties"]
    assert set(props) == {f["id"] for f in model_fields()} | FileSettings.model_fields.keys()
    for field in model_fields():
        prop = props[field["id"]]
        assert str(prop["default"]) == str(field["default"])
        if field["type"] == "select" and "enum" in prop:
            assert prop["enum"] == [option["value"] for option in field["options"]]
    fragment = YoloPlugin().get_ui_fragment()
    assert '"/api/plugins/yolo/configuration"' in fragment
    assert "__WORKER_DEFAULT__" not in fragment


@pytest.mark.parametrize("mode", ["train", "collect"])
def test_browser_and_mcp_freeze_identical_jobs(client, mode):
    form = {"mode": mode, "task_type": "detection", "train_table_url": "/tmp/train", "val_table_url": "/tmp/val"}
    settings = {"epochs": 1, "workers": 0, "imgsz": 96, "instance_embeddings_dim": 0}
    api = client.post("/configuration", json={**form, "params": settings})
    browser = client.post("/configuration", json={**form, "params": {k: str(v) for k, v in settings.items()}})
    assert api.status_code == browser.status_code == 200
    assert api.json() == browser.json()
    body = api.json()["params"]
    assert body["image_resize_max_edge"] == 96
    assert body["project_config"]["params"]["workers"] == 0
    assert body["project_config"]["params"]["ground_truth_instance_embeddings"] is False


@pytest.mark.parametrize(
    ("mode", "latest", "extra", "size"),
    [
        ("train", False, "imgsz=128 imgsz=192", 192),
        ("train", False, "imgsz=128 imgsz=invalid", None),
        ("train", False, "imgsz=8193", None),
        ("train", True, "imgsz=128", None),
        ("collect", False, "imgsz=128", 640),
    ],
)
def test_size_tracks_actual_trainer_arguments(client, mode, latest, extra, size):
    response = client.post(
        "/configuration",
        json={
            "train_table_url": "/tmp/train",
            "task_type": "detection",
            "mode": mode,
            "use_latest": latest,
            "params": {"extra_args": extra},
        },
    )
    assert response.status_code == 200
    assert response.json()["params"]["image_resize_max_edge"] == size


@pytest.mark.parametrize("task", TASKS)
def test_defaults_use_detected_table_task(client, monkeypatch, task):
    monkeypatch.setattr(routes, "detect_task", lambda url: {"task": task, "project_name": "Example"})
    body = client.post("/configuration", json={"train_table_url": "/tmp/train"}).json()["params"]
    job = body["project_config"]
    assert body["project_name"] == "Example"
    assert job["task_type"] == task
    checkpoints = next(field["options"] for field in model_fields() if field["id"] == "model")
    assert job["params"]["model"] == next(opt["value"] for opt in checkpoints if opt["task"] == task)
    assert ("instance_embeddings_dim" in job["params"]) == (task != "classification")


@pytest.mark.parametrize(
    "change",
    [
        {"train_table_url": "  "},
        {"run_target": {"target": "local"}},
        {"params": {"_project_root_url": "/tmp"}},
        {"params": {"epochs": 0}},
        {"params": {"workers": 33}},
        {"params": {"instance_embeddings_dim": 64}},
        {"params": {"model": "yolov8n-cls.pt"}},
    ],
)
def test_bad_settings_rejected_before_submission(client, change):
    response = client.post("/configuration", json={"task_type": "detection", "train_table_url": "/tmp/train", **change})
    assert response.status_code == 400
