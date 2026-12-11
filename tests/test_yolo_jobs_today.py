# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""Train and collect as a worker runs them: what the Ultralytics integration is handed, what the run records, and
the job's events, for the body today's page sends and the body YOLO 0.2.7's page sent."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("tlc_plugin_sdk.page_harness")

from conftest import CLASSES, PLUGIN_DIR, RUN, TRAIN, VAL, Ultralytics
from tlc_plugin_sdk.harness import PluginHarness
from tlc_plugin_sdk.job_context import JobContext

from tlc_plugin_yolo import models

# What today's page posts to /configuration: its number fields as typed, its checkboxes as booleans.
PAGE_PARAMS = {
    "model": "yolov8s.pt",
    "epochs": "2",
    "batch": "8",
    "imgsz": "320",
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
PAGE_FORM = {
    "run_name": "first",
    "project_name": "Pets",
    "model_name": "yolov8",
    "mode": "train",
    "task_type": "detection",
    "train_table_url": TRAIN,
    "val_table_url": VAL,
    "use_latest": False,
    "params": PAGE_PARAMS,
    "id": "",
    "name": "",
}
# The same settings as /configuration answers them, in the run body and in the run's recorded form.
PARAMS = {
    "pretrained_model_url": "",
    "copy_model_to_run": True,
    "workers": 8,
    "model": "yolov8s.pt",
    "epochs": 2,
    "batch": 8,
    "imgsz": 320,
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
# What the integration's Settings gets in both modes, and in Train only.
SETTINGS = {
    "project_name": "Pets",
    "run_name": "first",
    "image_embeddings_dim": 2,
    "image_embeddings_reducer": "umap",
    "conf_thres": 0.1,
    "max_det": 300,
    "collect_loss": False,
    "sampling_weights": False,
    "exclude_zero_weight_collection": False,
    "instance_embeddings_dim": 2,
    "instance_embeddings_reducer": "umap",
    "ground_truth_instance_embeddings": True,
    "root_url": "s3://bucket/root",
}
TRAIN_SETTINGS = {
    "exclude_zero_weight_training": False,
    "collection_val_only": False,
    "collection_disable": False,
    "collection_epoch_interval": 1,
}
# YOLO 0.2.7's page saved the form as a config, then sent it inline with the config's id. Its numbers are text,
# its form had no Collect loss, and it kept alias overrides inside the parameters.
OLD_ID = "6f1d8c1e-0d0f-4d55-9a4e-3f2b8b0a7c11"
OLD_PARAMS = {
    "model": "yolov5su.pt",
    "epochs": "1",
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
    "sampling_weights": False,
    "exclude_zero_weight_training": False,
    "exclude_zero_weight_collection": False,
    "collection_disable": False,
    "collection_val_only": False,
    "collection_epoch_start": "",
    "collection_epoch_interval": "1",
    "instance_embeddings_dim": "2",
    "instance_embeddings_reducer": "umap",
    "ground_truth_instance_embeddings": True,
    "_alias_overrides": {"enabled": True, "overrides": [{"token": "<DATA>", "path": "/data/pets"}]},
    "copy_model_to_run": True,
    "workers": 8,
}
OLD_FORM = {
    "id": OLD_ID,
    "name": "2026-10-01 yolov5su detection",
    "run_name": "",
    "project_name": "Pets",
    "model_name": "yolov8",
    "mode": "train",
    "task_type": "detection",
    "train_table_url": TRAIN,
    "val_table_url": "",
    "use_latest": False,
    "params": OLD_PARAMS,
}
OLD_BODY = {"project_id": OLD_ID, "project_name": "Pets", "project_config": OLD_FORM}


@pytest.fixture
def harness(ultralytics: Ultralytics) -> Any:
    with PluginHarness.from_manifest(PLUGIN_DIR) as harnessed:
        yield harnessed


def _body(harness: PluginHarness, form: dict[str, Any]) -> dict[str, Any]:
    """The run body today's page starts: /configuration's answer to its form, with the root the host stamps."""
    response = harness.post("/configuration", json_body=form)
    assert response.status_code == 200, response.text
    return {**response.json()["params"], "project_root_url": "s3://bucket/root"}


def _form(**changes: Any) -> dict[str, Any]:
    params = changes.pop("params", {})
    return {**PAGE_FORM, **changes, "params": {**PAGE_PARAMS, **params}}


def _of(events: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [event for event in events if event["event"] == kind]


def _progress(events: list[dict[str, Any]]) -> list[tuple[float, str]]:
    return [(event["percent"], event["label"]) for event in _of(events, "progress")]


def _custom(events: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    return [event["payload"] for event in _of(events, "custom") if event["name"] == name]


def _output(call: dict[str, Any], ultralytics: Ultralytics) -> dict[str, Any]:
    """A train or collect call without its output folder, after checking it is a new one under the worker's home."""
    call = dict(call)
    assert call.pop("project") == str(ultralytics.jobs)
    assert call.pop("name").startswith("job-")
    return call


def _checkpoint(ultralytics: Ultralytics, name: str) -> str:
    return str(ultralytics.home / ".3lc-training" / "yolo" / "weights" / name)


def test_todays_page_body_trains_on_its_tables(harness: PluginHarness, ultralytics: Ultralytics) -> None:
    body = _body(harness, PAGE_FORM)
    assert body == {
        "project_config": {**PAGE_FORM, "params": PARAMS},
        "project_id": "",
        "project_name": "Pets",
        "image_resize_max_edge": 320,
        "project_root_url": "s3://bucket/root",
    }
    events = harness.run_job(body)

    assert events[-1] == {"event": "done", "status": "completed", "job_id": "job-1"}
    (made,) = ultralytics.yolo
    assert made["model"] == _checkpoint(ultralytics, "yolov8s.pt")
    assert made["task"] == "detect"
    assert _output(made["train"], ultralytics) == {
        "tables": {"train": TRAIN, "val": VAL},
        "epochs": 2,
        "batch": 8,
        "imgsz": 320,
        "lr0": 0.01,
        "lrf": 0.01,
        "optimizer": "auto",
        "patience": 50,
        "workers": 8,
        "device": None,
        "settings": {**SETTINGS, **TRAIN_SETTINGS},
        "exist_ok": True,
    }
    assert ultralytics.settings == [{**SETTINGS, **TRAIN_SETTINGS}]

    assert [event["run_url"] for event in _of(events, "result")] == [RUN]
    assert _progress(events) == [
        (25.0, "Epoch 1/2"),
        (50.0, "Epoch 1/2"),
        (50.0, "Epoch 1/2"),
        (75.0, "Epoch 2/2"),
        (100.0, "Epoch 2/2"),
        (100.0, "Epoch 2/2"),
        (100.0, "Done"),
    ]
    # The page's own panel draws from these: each batch, then each epoch's metrics.
    batch = {"phase": "train", "total_batches": 2}
    assert [(p["epoch"], p["total_epochs"], p["metrics"]) for p in _custom(events, "epoch_progress")] == [
        (1, 2, {**batch, "batch": 1, "batch_frac": 0.5}),
        (1, 2, {**batch, "batch": 2, "batch_frac": 1.0}),
        (1, 2, {**batch, "batch": 2, "batch_frac": 1.0, "metrics/mAP50(B)": 0.5}),
        (2, 2, {**batch, "batch": 1, "batch_frac": 0.5, "metrics/mAP50(B)": 0.5}),
        (2, 2, {**batch, "batch": 2, "batch_frac": 1.0, "metrics/mAP50(B)": 0.5}),
        (2, 2, {**batch, "batch": 2, "batch_frac": 1.0, "metrics/mAP50(B)": 0.5}),
    ]
    status = _custom(events, "job_status")
    assert status[0] == {"job_id": "job-1", "status": "running", "message": "Training started"}
    assert {payload["status"] for payload in status} == {"running"}

    # The run keeps the form it ran with, and where Ultralytics wrote on this worker.
    recorded = ultralytics.run.parameters
    assert recorded["3LC/form"] == {
        "project_name": "Pets",
        "run_name": "first",
        "model_name": "yolov8",
        "mode": "train",
        "task_type": "detection",
        "train_table_url": TRAIN,
        "val_table_url": VAL,
        "use_latest": False,
        "params": PARAMS,
    }
    assert Path(recorded["ultralytics_output_dir"]).parent == ultralytics.jobs.resolve()
    assert recorded["ultralytics_output_host"]
    assert ultralytics.run.status == "running"


def test_todays_page_body_collects_on_its_tables(harness: PluginHarness, ultralytics: Ultralytics) -> None:
    events = harness.run_job(_body(harness, _form(mode="collect")))

    assert events[-1] == {"event": "done", "status": "completed", "job_id": "job-1"}
    (made,) = ultralytics.yolo
    assert (made["model"], made["task"]) == (_checkpoint(ultralytics, "yolov8s.pt"), "detect")
    # Collect takes no epochs, rates, optimizer, patience or workers: it runs the checkpoint on both tables.
    assert _output(made["collect"], ultralytics) == {
        "tables": {"train": TRAIN, "val": VAL},
        "settings": SETTINGS,
        "batch": 8,
        "imgsz": 320,
        "device": None,
        "exist_ok": True,
    }
    assert [event["run_url"] for event in _of(events, "result")] == [RUN]
    assert _progress(events) == [(50.0, "Collecting batch 1/2"), (100.0, "Collecting batch 2/2"), (100.0, "Done")]
    assert _custom(events, "job_status")[0]["message"] == "Collection started"
    assert ultralytics.run.parameters["3LC/form"]["mode"] == "collect"
    assert ultralytics.run.parameters["3LC/form"]["params"] == PARAMS


def test_without_a_validation_table_train_skips_validation_and_collect_reads_one_table(
    harness: PluginHarness, ultralytics: Ultralytics
) -> None:
    for mode in ("train", "collect"):
        assert harness.run_job(_body(harness, _form(mode=mode, val_table_url="")))[-1]["event"] == "done"
    trained, collected = ultralytics.yolo
    # Ultralytics needs a validation table to train: it gets the train table, and is told not to validate.
    assert trained["train"]["tables"] == {"train": TRAIN, "val": TRAIN}
    assert trained["train"]["val"] is False
    assert collected["collect"]["tables"] == {"train": TRAIN}
    assert ultralytics.run.parameters["3LC/form"]["val_table_url"] == ""


def test_a_body_without_a_run_name_or_project_lets_the_integration_choose(
    harness: PluginHarness, ultralytics: Ultralytics
) -> None:
    for mode in ("train", "collect"):
        harness.run_job(_body(harness, _form(mode=mode, run_name="", project_name="")))
    trained, collected = ultralytics.settings
    # Training names its run itself; collection leaves the name to the integration. Neither names a
    # project: the integration takes the train table's.
    assert trained["run_name"]
    assert "run_name" not in collected
    assert "project_name" not in trained
    assert "project_name" not in collected


def test_a_classification_table_trains_a_classifier_without_instance_embeddings(
    harness: PluginHarness, ultralytics: Ultralytics
) -> None:
    # The page draws no instance embedding fields for a classification table, and offers -cls checkpoints.
    params = {key: value for key, value in PAGE_PARAMS.items() if not key.startswith(("instance", "ground"))}
    form = {
        **PAGE_FORM,
        "task_type": "classification",
        "train_table_url": CLASSES,
        "val_table_url": "",
        "params": {**params, "model": "yolov8n-cls.pt"},
    }
    body = _body(harness, form)
    assert not [key for key in body["project_config"]["params"] if key.startswith(("instance", "ground"))]

    assert harness.run_job(body)[-1]["event"] == "done"
    (made,) = ultralytics.yolo
    assert (made["model"], made["task"]) == (_checkpoint(ultralytics, "yolov8n-cls.pt"), "classify")
    (settings,) = ultralytics.settings
    assert settings["instance_embeddings_dim"] == 0
    assert settings["ground_truth_instance_embeddings"] is False


def test_a_pretrained_checkpoint_replaces_the_named_one(
    harness: PluginHarness, ultralytics: Ultralytics, tmp_path: Path
) -> None:
    checkpoint = tmp_path / "checkpoints" / "best.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"best")
    ultralytics.best = True
    form = _form(params={"pretrained_model_url": str(checkpoint), "copy_model_to_run": False})
    for mode in ("train", "collect"):
        assert harness.run_job(_body(harness, {**form, "mode": mode}))[-1]["event"] == "done"

    trained, collected = ultralytics.yolo
    assert trained["model"] == collected["model"] == str(checkpoint)
    # Training records the checkpoint it started from and where its best weights are.
    recorded = ultralytics.run.parameters
    assert recorded["model_name"] == "yolov8s.pt"
    assert recorded["model_source"] == str(checkpoint)
    assert Path(recorded["model_path"]).name == "best.pt"
    assert Path(recorded["model_path"]).parent.parent.parent == ultralytics.jobs


@pytest.mark.parametrize("mode", ["train", "collect"])
def test_a_pretrained_path_in_the_home_folder_reaches_yolo_expanded(
    harness: PluginHarness, ultralytics: Ultralytics, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    monkeypatch.setenv("HOME", str(ultralytics.home))
    checkpoint = ultralytics.home / "models" / "best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"best")
    form = _form(mode=mode, params={"pretrained_model_url": "~/models/best.pt"})
    assert harness.run_job(_body(harness, form))[-1]["event"] == "done"
    assert ultralytics.yolo[0]["model"] == str(checkpoint)


def test_use_latest_runs_on_the_newest_revisions_and_records_them(
    harness: PluginHarness, ultralytics: Ultralytics
) -> None:
    ultralytics.latest = {TRAIN: TRAIN + "-v2", VAL: VAL + "-v2"}
    body = _body(harness, _form(use_latest=True))
    # Compute's image resize needs fixed revisions: the body names no size to resize to.
    assert body["image_resize_max_edge"] is None

    assert harness.run_job(body)[-1]["event"] == "done"
    assert ultralytics.yolo[0]["train"]["tables"] == {"train": TRAIN + "-v2", "val": VAL + "-v2"}
    form = ultralytics.run.parameters["3LC/form"]
    assert (form["train_table_url"], form["val_table_url"], form["use_latest"]) == (TRAIN + "-v2", VAL + "-v2", False)


def test_a_latest_revision_that_cannot_be_found_trains_on_the_given_tables(
    harness: PluginHarness, ultralytics: Ultralytics
) -> None:
    ultralytics.latest = {TRAIN: TRAIN + "-v2", VAL: FileNotFoundError("No revisions of val")}
    events = harness.run_job(_body(harness, _form(use_latest=True)))

    assert events[-1]["event"] == "done"
    assert "Warning: could not resolve .latest(): No revisions of val" in [e["message"] for e in _of(events, "log")]
    # The train table's newest revision was found before the validation table's failed, and is used.
    assert ultralytics.yolo[0]["train"]["tables"] == {"train": TRAIN + "-v2", "val": VAL}


def test_a_0_2_7_body_trains_as_its_saved_config_says(harness: PluginHarness, ultralytics: Ultralytics) -> None:
    # YOLO 0.2.7's page saved the config first.
    saved = harness.post("/projects", json_body=OLD_FORM).json()
    assert saved["id"] == OLD_ID
    events = harness.run_job(OLD_BODY)

    assert events[-1] == {"event": "done", "status": "completed", "job_id": "job-1"}
    (made,) = ultralytics.yolo
    assert (made["model"], made["task"]) == (_checkpoint(ultralytics, "yolov5su.pt"), "detect")
    train = _output(made["train"], ultralytics)
    settings = train.pop("settings")
    assert train == {
        "tables": {"train": TRAIN, "val": TRAIN},
        "epochs": 1,
        "batch": 16,
        "imgsz": 640,
        "lr0": 0.01,
        "lrf": 0.01,
        "optimizer": "auto",
        "patience": 50,
        "workers": 8,
        "device": None,
        "exist_ok": True,
        "val": False,
    }
    # Training names its run; a body with no project root leaves the run under the worker's own.
    assert settings.pop("run_name")
    named = {key: value for key, value in SETTINGS.items() if key not in ("run_name", "root_url")}
    assert settings == {**named, **TRAIN_SETTINGS}
    assert _progress(events) == [(50.0, "Epoch 1/1"), (100.0, "Epoch 1/1"), (100.0, "Epoch 1/1"), (100.0, "Done")]

    # The run keeps the form as typed, without the alias overrides; the saved config gets its last run.
    form = ultralytics.run.parameters["3LC/form"]
    assert form["params"] == {key: value for key, value in OLD_PARAMS.items() if key != "_alias_overrides"}
    assert (form["model_name"], form["run_name"], form["val_table_url"]) == ("yolov8", "", "")
    (listed,) = harness.get("/projects").json()
    assert listed["last_run"]


def test_a_body_whose_config_is_gone_or_missing_is_refused(harness: PluginHarness, ultralytics: Ultralytics) -> None:
    assert harness.run_job({"project_id": "gone"})[-1] == {
        "event": "error",
        "message": "Project not found",
        "job_id": "job-1",
    }
    assert harness.run_job({"project_name": "Pets"})[-1]["message"] == "project_config is required"
    assert ultralytics.yolo == []


def test_a_worker_whose_model_did_not_load_says_why(ultralytics: Ultralytics, monkeypatch: pytest.MonkeyPatch) -> None:
    # The integration does not import on this worker.
    models.MODEL_REGISTRY.clear()
    monkeypatch.delitem(sys.modules, "tlc_plugin_yolo.models.yolo")
    monkeypatch.delattr(models, "yolo")
    monkeypatch.setitem(sys.modules, "tlc_ultralytics", None)
    with PluginHarness.from_manifest(PLUGIN_DIR) as harness:
        body = _body(harness, PAGE_FORM)
        assert harness.run_job(body)[-1]["message"] == (
            "No training models are available on this worker because model discovery failed: "
            "ModuleNotFoundError: import of tlc_ultralytics halted; None in sys.modules "
            "The [yolo] extra is not installed in this plugin's environment: reinstall the plugin with it."
        )


def test_a_failure_in_training_ends_the_job_with_its_exception_after_the_run_was_published(
    harness: PluginHarness, ultralytics: Ultralytics
) -> None:
    ultralytics.failure = RuntimeError("CUDA out of memory")
    events = harness.run_job(_body(harness, PAGE_FORM))

    assert events[-1] == {"event": "error", "message": "RuntimeError: CUDA out of memory", "job_id": "job-1"}
    assert [event["run_url"] for event in _of(events, "result")] == [RUN]
    assert "3LC/form" not in ultralytics.run.parameters
    assert "ultralytics_output_dir" in ultralytics.run.parameters


def _stopped(harness: PluginHarness, ultralytics: Ultralytics, body: dict[str, Any], tmp_path: Path) -> list[Any]:
    """Run the job on ``run_job`` itself and stop it after its first batch, as a person's Stop does."""
    events: list[dict[str, Any]] = []
    cancel = threading.Event()
    ultralytics.between_batches = cancel.set
    harness.plugin.run_job(JobContext("job-1", body, tmp_path, sink=events.append, cancel_event=cancel))
    return events


def test_a_stopped_training_stops_collecting_and_marks_its_run_cancelled(
    harness: PluginHarness, ultralytics: Ultralytics, tmp_path: Path
) -> None:
    events = _stopped(harness, ultralytics, _body(harness, PAGE_FORM), tmp_path)

    assert [event["run_url"] for event in _of(events, "result")] == [RUN]
    assert _progress(events) == [(25.0, "Epoch 1/2")]
    assert "Stop requested — aborting after current batch..." in [e["message"] for e in _of(events, "log")]
    assert _custom(events, "job_status")[-1] == {
        "job_id": "job-1",
        "status": "cancelled",
        "message": "Job stopped by user",
    }
    # Ultralytics' final evaluation after the loop collects nothing, and the run says it was stopped.
    settings = ultralytics.trainer._settings
    assert settings.collection_disable is True
    assert (settings.image_embeddings_dim, settings.instance_embeddings_dim) == (0, 0)
    assert ultralytics.run.status == "cancelled"
    assert "3LC/form" not in ultralytics.run.parameters


def test_a_stopped_collection_marks_its_run_cancelled(
    harness: PluginHarness, ultralytics: Ultralytics, tmp_path: Path
) -> None:
    events = _stopped(harness, ultralytics, _body(harness, _form(mode="collect")), tmp_path)

    assert [event["run_url"] for event in _of(events, "result")] == [RUN]
    assert _progress(events) == [(50.0, "Collecting batch 1/2")]
    assert "Collection stopped by user" in [e["message"] for e in _of(events, "log")]
    assert _custom(events, "job_status")[-1]["status"] == "cancelled"
    assert ultralytics.run.status == "cancelled"
    assert "3LC/form" not in ultralytics.run.parameters
