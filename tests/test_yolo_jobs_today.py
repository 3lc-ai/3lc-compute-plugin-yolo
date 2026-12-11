# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""Train and collect as a worker runs them: what the Ultralytics integration is handed, what the run records, and
the job's events, for the body today's page starts and for a preset YOLO 0.2.7 saved."""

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
from tlc_plugin_sdk.request import validate_request

from tlc_plugin_yolo import models
from tlc_plugin_yolo.request import FIELD_MODES, YoloRequest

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
# The request /configuration answers for that form, with the project and run name the host reads too.
REQUEST = {
    "train_table_url": TRAIN,
    "val_table_url": VAL,
    "use_latest": False,
    "mode": "train",
    "task": "",
    "model_family": "yolov8",
    "model_size": "small",
    "pretrained_model_url": "",
    "copy_model_to_run": True,
    "workers": 8,
    "epochs": 2,
    "batch": 8,
    "imgsz": 320,
    "lr0": 0.01,
    "lrf": 0.01,
    "optimizer": "auto",
    "patience": 50,
    "device": "",
    "extra_args": {},
    "image_embeddings_dim": 2,
    "image_embeddings_reducer": "umap",
    "conf_thres": 0.1,
    "max_det": 300,
    "collect_loss": False,
    "sampling_weights": False,
    "exclude_zero_weight_training": False,
    "exclude_zero_weight_collection": False,
    "collection_disable": False,
    "collection_val_only": False,
    "collection_epoch_start": None,
    "collection_epoch_interval": 1,
    "instance_embeddings_reducer": "umap",
    "instance_embeddings_dim": 2,
    "ground_truth_instance_embeddings": True,
    "project": "Pets",
    "run": "first",
    "config_id": "",
}
BODY = {**REQUEST, "project_name": "Pets", "run_name": "first"}
# What the run records: the request without the preset, and in Collect without the fields only training uses.
FORM = {key: value for key, value in REQUEST.items() if key != "config_id"}
COLLECTED = {key: value for key, value in FORM.items() if key not in FIELD_MODES} | {"mode": "collect"}
# What the summary of a training of that form details.
DETAILS = {
    "run": "run-1",
    "epochs": "2 of 2",
    "task": "detection",
    "task from labels": "detection",
    "checkpoint": "yolov8s.pt",
    "train rows": 10,
    "validation rows": 10,
    "project": "Pets",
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
# A preset YOLO 0.2.7's page saved, as today's page applies and posts it. Its numbers are text, its form had no
# Collect loss, and it kept alias overrides inside the parameters.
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
# The body YOLO 0.2.7's page started.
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


def _outputs(events: list[dict[str, Any]]) -> dict[str, Any]:
    """The job's outputs by name, the last value of each."""
    return {event["name"]: event["value"] for event in _of(events, "output")}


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
    assert body == {**BODY, "project_root_url": "s3://bucket/root"}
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
    # Each epoch's validation metrics are the job card's metric cards.
    assert [(event["label"], event["value"]) for event in _of(events, "metric")] == [("mAP50(B)", 0.5)] * 2
    outputs = _outputs(events)
    assert outputs["title"] == "first · yolov8s · Train"
    assert outputs["run"] == {"url": RUN, "name": "run-1", "metrics": {"metrics/mAP50(B)": 0.5}}
    assert outputs["summary"] == {"message": "Trained yolov8s on pets/train for 2 epochs.", "details": DETAILS}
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

    # The run keeps the request it ran, and where Ultralytics wrote on this worker.
    recorded = ultralytics.run.parameters
    assert recorded["3LC/form"] == FORM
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
    assert _outputs(events)["summary"]["message"] == "Collected 3LC metrics with yolov8s on pets/train and pets/val."
    assert ultralytics.run.parameters["3LC/form"] == COLLECTED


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


def test_a_body_without_a_run_name_or_project_goes_into_the_train_tables_project(
    harness: PluginHarness, ultralytics: Ultralytics
) -> None:
    for mode in ("train", "collect"):
        harness.run_job(_body(harness, _form(mode=mode, run_name="", project_name="")))
    trained, collected = ultralytics.settings
    # Training names its run itself; collection leaves the name to the integration.
    assert trained["run_name"]
    assert "run_name" not in collected
    assert trained["project_name"] == collected["project_name"] == "Pets"


def test_a_classification_table_trains_a_classifier_without_instance_embeddings(
    harness: PluginHarness, ultralytics: Ultralytics
) -> None:
    # The page draws no instance embedding fields for a classification table, and offers -cls checkpoints. The body
    # has those fields at their defaults: the plan turns them off for the task.
    params = {key: value for key, value in PAGE_PARAMS.items() if not key.startswith(("instance", "ground"))}
    form = {
        **PAGE_FORM,
        "task_type": "classification",
        "train_table_url": CLASSES,
        "val_table_url": "",
        "params": {**params, "model": "yolov8n-cls.pt"},
    }
    body = _body(harness, form)
    assert (body["model_family"], body["model_size"], body["task"]) == ("yolov8", "nano", "")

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
    # Compute's image resize reads use_latest, and resizes only fixed revisions.
    assert body["use_latest"] is True

    assert harness.run_job(body)[-1]["event"] == "done"
    assert ultralytics.yolo[0]["train"]["tables"] == {"train": TRAIN + "-v2", "val": VAL + "-v2"}
    form = ultralytics.run.parameters["3LC/form"]
    assert (form["train_table_url"], form["val_table_url"], form["use_latest"]) == (TRAIN + "-v2", VAL + "-v2", False)


def test_a_latest_revision_that_cannot_be_found_is_refused(harness: PluginHarness, ultralytics: Ultralytics) -> None:
    ultralytics.latest = {TRAIN: TRAIN + "-v2", VAL: FileNotFoundError("No revisions of val")}
    events = harness.run_job(_body(harness, _form(use_latest=True)))

    assert events[-1] == {
        "event": "error",
        "message": "val_table_url: Its latest revision can't be found: turn off Use the latest table revision, "
        "or choose another table",
        "job_id": "job-1",
    }
    assert ultralytics.yolo == []


def test_a_0_2_7_preset_trains_as_it_says(harness: PluginHarness, ultralytics: Ultralytics) -> None:
    # YOLO 0.2.7's page saved the preset; today's page applies it and posts it, with its id, to /configuration.
    saved = harness.post("/projects", json_body=OLD_FORM).json()
    assert saved["id"] == OLD_ID
    events = harness.run_job(_body(harness, OLD_FORM))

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
    # Training names its run.
    assert settings.pop("run_name")
    assert settings == {**{key: value for key, value in SETTINGS.items() if key != "run_name"}, **TRAIN_SETTINGS}
    assert _progress(events) == [(50.0, "Epoch 1/1"), (100.0, "Epoch 1/1"), (100.0, "Epoch 1/1"), (100.0, "Done")]

    # The run keeps the request it ran, without the alias overrides; the preset gets its last run.
    form = ultralytics.run.parameters["3LC/form"]
    assert (form["model_family"], form["model_size"], form["run"], form["val_table_url"]) == (
        "yolov5u",
        "small",
        "",
        "",
    )
    assert "_alias_overrides" not in form
    (listed,) = harness.get("/projects").json()
    assert listed["last_run"]


def test_a_0_2_7_body_is_refused(harness: PluginHarness, ultralytics: Ultralytics) -> None:
    # Only 0.2.7's page sent it, and that page goes with the update: a job queued across it is refused.
    assert harness.run_job(OLD_BODY)[-1] == {
        "event": "error",
        "message": "train_table_url: Field required\n"
        "project_id: Extra inputs are not permitted\n"
        "project_config: Extra inputs are not permitted",
        "job_id": "job-1",
    }
    assert ultralytics.yolo == []


def test_a_body_without_a_train_table_or_with_one_that_is_gone_is_refused(
    harness: PluginHarness, ultralytics: Ultralytics
) -> None:
    assert harness.run_job({"project_name": "Pets"})[-1] == {
        "event": "error",
        "message": "train_table_url: Field required",
        "job_id": "job-1",
    }
    assert harness.run_job({**BODY, "train_table_url": TRAIN + "-gone"})[-1]["message"] == (
        "train_table_url: The table can't be opened: choose a table that exists"
    )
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


@pytest.mark.parametrize(
    ("failure", "sentence"),
    [
        (
            RuntimeError("DataLoader worker exited unexpectedly"),
            "Training failed: try again, and see the Compute Service's log if it fails again",
        ),
        (
            RuntimeError("CUDA out of memory"),
            "Training ran out of memory: lower Batch Size or Image Size, or choose a smaller model size",
        ),
    ],
)
def test_a_failure_in_training_ends_the_job_with_a_sentence_after_the_run_was_published(
    harness: PluginHarness, ultralytics: Ultralytics, failure: Exception, sentence: str
) -> None:
    ultralytics.failure = failure
    events = harness.run_job(_body(harness, PAGE_FORM))

    assert events[-1] == {"event": "error", "message": sentence, "job_id": "job-1"}
    assert [event["run_url"] for event in _of(events, "result")] == [RUN]
    assert _outputs(events)["summary"] == {
        "message": "Training failed before its first epoch ended.",
        "details": {**DETAILS, "epochs": "0 of 2"},
    }
    assert "3LC/form" not in ultralytics.run.parameters
    assert "ultralytics_output_dir" in ultralytics.run.parameters


def _stopped(harness: PluginHarness, ultralytics: Ultralytics, body: dict[str, Any], tmp_path: Path) -> list[Any]:
    """Run the job on ``run_job`` itself and stop it after its first batch, as a person's Stop does."""
    events: list[dict[str, Any]] = []
    cancel = threading.Event()
    ultralytics.between_batches = cancel.set
    ctx = JobContext("job-1", body, tmp_path, sink=events.append, cancel_event=cancel)
    ctx.request = validate_request(YoloRequest, body)
    harness.plugin.run_job(ctx)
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
    assert _outputs(events)["summary"]["message"] == "Training stopped before its first epoch ended."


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
    assert _outputs(events)["summary"]["message"] == "Collection stopped; the run keeps what it collected."
