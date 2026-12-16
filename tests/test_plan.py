# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""What a YOLO job plans before it runs, on fakes of the tables: the task, the checkpoint, the tables and the project,
and what each refusal says about which field."""

from __future__ import annotations

from typing import Any

import pytest
from conftest import CLASSES, TRAIN, VAL, Ultralytics
from tlc_plugin_sdk.request import RequestProblems

from tlc_plugin_yolo.plan import Plan, plan_training
from tlc_plugin_yolo.request import YoloRequest

UNLABELLED = "s3://bucket/root/Pets/datasets/pets/tables/unlabelled"
SEGMENTS = "s3://bucket/root/Pets/datasets/pets/tables/segments"
POSES = "s3://bucket/root/Pets/datasets/pets/tables/poses"


@pytest.fixture
def tables(ultralytics: Ultralytics) -> Ultralytics:
    ultralytics.tables.update({UNLABELLED: "", SEGMENTS: "segmentation", POSES: "pose"})
    return ultralytics


def _plan(host_project: str = "", **values: Any) -> Plan:
    return plan_training(YoloRequest(**{"train_table_url": TRAIN, **values}), host_project)


def _refused(host_project: str = "", **values: Any) -> tuple[str, str]:
    with pytest.raises(RequestProblems) as refused:
        _plan(host_project, **values)
    (problem,) = refused.value.problems
    return problem["field"], problem["message"]


def test_the_task_is_the_labels_and_names_the_family_s_checkpoint(tables: Ultralytics) -> None:
    plan = _plan(val_table_url=VAL, model_family="yolo11", model_size="small")
    assert (plan.task, plan.named, plan.checkpoint) == ("detection", "yolo11s.pt", "yolo11s.pt")
    assert plan.facts() == {
        "task": "detection",
        "task from labels": "detection",
        "checkpoint": "yolo11s.pt",
        "train rows": 10,
        "validation rows": 10,
        "project": "Pets",
    }
    assert _plan(train_table_url=SEGMENTS).named == "yolov8n-seg.pt"


def test_a_task_other_than_the_labels_is_refused(tables: Ultralytics) -> None:
    assert _refused(task="segmentation") == ("task", "The labels show detection: choose From the labels")
    assert _plan(task="detection").task == "detection"


def test_labels_without_a_task_take_the_chosen_one_or_the_pretrained_checkpoint_s(tables: Ultralytics) -> None:
    assert _refused(train_table_url=UNLABELLED) == ("task", "The labels don't show a task: choose one")
    chosen = _plan(train_table_url=UNLABELLED, task="pose", model_size="large")
    assert (chosen.labels, chosen.task, chosen.checkpoint) == ("", "pose", "yolov8l-pose.pt")
    pretrained = _plan(train_table_url=UNLABELLED, pretrained_model_url="/models/best.pt")
    assert (pretrained.task, pretrained.named, pretrained.checkpoint) == ("", "", "/models/best.pt")
    assert pretrained.facts()["task"] == "from the checkpoint"
    assert pretrained.facts()["task from labels"] == "none"


def test_a_pretrained_checkpoint_replaces_the_family_s(tables: Ultralytics) -> None:
    plan = _plan(pretrained_model_url="s3://bucket/models/best.pt")
    assert (plan.task, plan.named, plan.checkpoint) == ("detection", "yolov8n.pt", "s3://bucket/models/best.pt")


def test_classification_collects_no_instance_embeddings(tables: Ultralytics) -> None:
    plan = _plan(train_table_url=CLASSES, instance_embeddings_reducer="pca", instance_embeddings_dim=64)
    assert (plan.task, plan.named) == ("classification", "yolov8n-cls.pt")
    assert (plan.request.instance_embeddings_dim, plan.request.ground_truth_instance_embeddings) == (0, False)
    assert _plan(instance_embeddings_reducer="pca", instance_embeddings_dim=64).request.instance_embeddings_dim == 64


def test_a_training_that_collects_no_metrics_asks_for_none(tables: Ultralytics) -> None:
    # The defaults ask for image and instance embeddings, which the integration refuses with collection disabled.
    assert _refused(collection_disable=True) == (
        "collection_disable",
        "Nothing is collected with it on: set Image Embeddings to Disabled and set Instance Embeddings to 0, or turn "
        "it off",
    )
    nothing = {"collection_disable": True, "image_embeddings_dim": 0, "instance_embeddings_dim": 0}
    assert _plan(**nothing).request.ground_truth_instance_embeddings is False
    assert _refused(**nothing, collection_epoch_start=3, collection_val_only=True) == (
        "collection_disable",
        "Nothing is collected with it on: empty Collection Start Epoch and turn off Collect metrics on the "
        "validation table only, or turn it off",
    )
    # A classification table's instance embedding fields are hidden, and turned off: they ask for nothing.
    assert _plan(train_table_url=CLASSES, collection_disable=True, image_embeddings_dim=0).task == "classification"
    # Collect has no such field: it collects.
    assert _plan(mode="collect", collection_disable=True).request.collection_disable is False


def test_yolov5u_has_only_detection_checkpoints(tables: Ultralytics) -> None:
    assert _plan(model_family="yolov5u", model_size="small").named == "yolov5su.pt"
    assert _refused(train_table_url=SEGMENTS, model_family="yolov5u") == (
        "model_family",
        "YOLOv5u has only detection checkpoints: choose YOLOv8 or YOLO11",
    )
    assert _plan(train_table_url=SEGMENTS, model_family="yolov5u", pretrained_model_url="/models/best.pt").task == (
        "segmentation"
    )


def test_use_latest_plans_on_the_newest_revisions_or_says_which_table_has_none(tables: Ultralytics) -> None:
    tables.latest = {TRAIN: TRAIN + "-v2", VAL: VAL + "-v2"}
    plan = _plan(val_table_url=VAL, use_latest=True)
    assert (plan.train.url, plan.val.url) == (TRAIN + "-v2", VAL + "-v2")
    assert _plan(val_table_url=VAL).train.url == TRAIN
    sentence = "Its latest revision can't be found: turn off Use the latest table revision, or choose another table"
    tables.latest = {TRAIN: LookupError("no revisions")}
    assert _refused(use_latest=True) == ("train_table_url", sentence)
    tables.latest = {TRAIN: TRAIN + "-v2", VAL: LookupError("no revisions")}
    assert _refused(val_table_url=VAL, use_latest=True) == ("val_table_url", sentence)


def test_a_table_with_several_label_columns_of_the_task_s_kind_is_refused_on_its_field(tables: Ultralytics) -> None:
    boxes = {"yolo_annotation": "bounding_boxes", "coco_annotation": "bounding_boxes"}
    tables.annotations[TRAIN] = {**boxes, "pascal_voc_annotation": "legacy_bounding_boxes"}
    sentence = (
        "The table has three box columns, yolo_annotation, coco_annotation and pascal_voc_annotation, and YOLO "
        "trains on one: choose a table with one box column"
    )
    assert _refused() == ("train_table_url", sentence)
    tables.annotations = {VAL: boxes}
    assert _refused(val_table_url=VAL) == (
        "val_table_url",
        "The table has two box columns, yolo_annotation and coco_annotation, and YOLO trains on one: choose a "
        "table with one box column",
    )
    tables.annotations = {SEGMENTS: {"masks": "segmentation", "polygons": "segmentation"}}
    assert _refused(train_table_url=SEGMENTS)[1].startswith("The table has two mask columns, masks and polygons")
    tables.annotations = {TRAIN: {"bbs": "bounding_boxes"}, VAL: {"bbs": "bounding_boxes"}}
    assert _plan(val_table_url=VAL).task == "detection"


def test_a_label_column_the_integration_refuses_for_another_reason_is_left_to_the_job(tables: Ultralytics) -> None:
    tables.annotations[TRAIN] = {"bbs": "bounding_boxes", "masks": "segmentation"}
    assert _plan().task == "detection"


def test_labels_without_class_names_are_refused_on_their_field(tables: Ultralytics) -> None:
    sentence = "The labels have no class names: choose a table whose label column names its classes"
    tables.nameless = {CLASSES}
    assert _refused(train_table_url=CLASSES) == ("train_table_url", sentence)
    tables.nameless = {VAL}
    assert _refused(val_table_url=VAL) == ("val_table_url", sentence)
    tables.nameless = {POSES}
    assert _refused(train_table_url=POSES) == ("train_table_url", sentence)
    tables.nameless = {UNLABELLED}
    assert _plan(train_table_url=UNLABELLED, pretrained_model_url="/models/best.pt").task == ""


def test_a_table_that_cannot_be_opened_is_refused_on_its_field(tables: Ultralytics) -> None:
    sentence = "The table can't be opened: choose a table that exists"
    assert _refused(train_table_url=TRAIN + "-gone") == ("train_table_url", sentence)
    assert _refused(val_table_url=VAL + "-gone") == ("val_table_url", sentence)


def test_the_run_goes_into_the_request_s_project_else_the_table_s_and_never_another_than_the_host_s(
    tables: Ultralytics,
) -> None:
    tables.project = "Shelter"
    assert _plan().project == "Shelter"
    assert _plan(project="Breeds").project == "Breeds"
    # The project a host fills in for a request that names none (the one a page was opened from) leaves the table's.
    assert _plan("Breeds").project == "Shelter"
    assert _plan("Breeds", project="Breeds").project == "Breeds"
    tables.project = ""
    assert _plan("Breeds").project == "Breeds", "a table in no project"
    assert _refused("Breeds", project="Pets") == (
        "project",
        "This job may write only to the project Breeds: leave project empty, or give Breeds",
    )


def test_with_use_latest_the_run_goes_into_the_given_table_s_project_not_its_latest_revision_s(
    tables: Ultralytics,
) -> None:
    # The train table's newest revision is in another project: a host that authorized the job for the given table's
    # project (a temporary GPU) never has the run written into that one.
    elsewhere = "s3://bucket/root/Other/datasets/pets/tables/train"
    tables.latest = {TRAIN: elsewhere}
    tables.projects = {elsewhere: "Other"}
    plan = _plan("Pets", use_latest=True)
    assert (plan.train.url, plan.train.project_name) == (elsewhere, "Other")
    assert (plan.project, plan.facts()["project"]) == ("Pets", "Pets")
    assert _plan(use_latest=True).project == "Pets", "with no project from the host either"
