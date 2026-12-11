# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""A YOLO job's plan: its tables, its task, its checkpoint and its project, decided before anything runs.

The check and the job plan the same way (:func:`plan_training`); the check answers with the plan's facts.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from tlc_plugin_sdk.request import RequestProblems
from tlc_plugin_sdk.shared.tables import open_table

from tlc_plugin_yolo.models import load_trainer
from tlc_plugin_yolo.request import TASKS, YoloRequest, checkpoint_name

if TYPE_CHECKING:
    from tlc_plugin_yolo.models.yolo import YOLOModel

logger = logging.getLogger(__name__)

#: A task without instances (classification) collects no instance embeddings.
NO_INSTANCES = {"instance_embeddings_dim": 0, "ground_truth_instance_embeddings": False}


@dataclass
class Plan:
    """What a job runs: the request, the opened tables, and what was decided from them."""

    request: YoloRequest  #: As asked, with the fields its task doesn't use turned off.
    trainer: YOLOModel
    train: Any  #: The train table; its latest revision with ``use_latest``.
    val: Any | None
    labels: str  #: The task the train table's labels show; ``""`` when they show none.
    task: str  #: The task trained; ``""`` when the pretrained checkpoint decides.
    named: str  #: The family's checkpoint for the size and task; ``""`` when the pretrained checkpoint decides.
    project: str  #: The 3LC project the run goes into; ``""`` when the table names none.

    @property
    def checkpoint(self) -> str:
        """What the model starts from: the pretrained checkpoint's path, or the family's checkpoint's name."""
        return self.request.pretrained_model_url or self.named

    def facts(self) -> dict[str, Any]:
        """What the check answers, for the page and the approval card."""
        facts: dict[str, Any] = {
            "task": self.task or "from the checkpoint",
            "task from labels": self.labels or "none",
            "checkpoint": self.checkpoint,
            "train rows": len(self.train),
        }
        if self.val is not None:
            facts["validation rows"] = len(self.val)
        if self.project:
            facts["project"] = self.project
        return facts


def labels_task(table: Any) -> str:
    """The task a table's labels show, or ``""`` when they show none YOLO trains."""
    from tlc_plugin_sdk.shared.modality import detect_modality_from_table

    modality = detect_modality_from_table(table).modality
    return modality if modality in TASKS else ""


def plan_training(request: YoloRequest, host_project: str = "") -> Plan:
    """What ``request`` runs: the model library loaded, its tables opened, the task, checkpoint and project.

    Args:
        request: The validated request.
        host_project: The project the host names in the run body (``project_name``); the check has none.

    Raises:
        RequestProblems: When the trainer can't load on this worker, a table or its latest revision can't be opened,
            the task can't be decided, the family has no checkpoint for it, or the run would go into another project
            than the host's.

    """
    trainer = load_trainer()
    train = open_table(request.train_table_url, "train_table_url")
    val = open_table(request.val_table_url, "val_table_url") if request.val_table_url else None
    if request.use_latest:
        train = _latest(train, "train_table_url")
        val = _latest(val, "val_table_url") if val is not None else None
    labels = labels_task(train)
    task = _task(request, labels)
    if task == "classification":
        request = request.model_copy(update=NO_INSTANCES)
    named = checkpoint_name(request.model_family, request.model_size, task) if task else ""
    if not named and not request.pretrained_model_url:
        msg = "YOLOv5u has only detection checkpoints: choose YOLOv8 or YOLO11"
        raise RequestProblems.one(msg, "model_family")
    return Plan(request, trainer, train, val, labels, task, named, _project(request, host_project, train))


def _latest(table: Any, field: str) -> Any:
    try:
        return table.latest()
    except Exception as error:
        logger.info("Could not find the latest revision of %s: %s", table.url, error)
        msg = "Its latest revision can't be found: turn off Use the latest table revision, or choose another table"
        raise RequestProblems.one(msg, field) from None


def _task(request: YoloRequest, labels: str) -> str:
    """The labels' task; the request's when the labels show none; ``""`` when only a pretrained checkpoint says."""
    if labels:
        if request.task and request.task != labels:
            msg = f"The labels show {labels}: choose From the labels"
            raise RequestProblems.one(msg, "task")
        return labels
    if request.task or request.pretrained_model_url:
        return request.task
    msg = "The labels don't show a task: choose one"
    raise RequestProblems.one(msg, "task")


def _project(request: YoloRequest, host_project: str, train: Any) -> str:
    """The host's project, else the request's, else the train table's.

    The host names a project when it authorized the job for one (a temporary GPU), and the page sends the two
    equal: a request that names another is refused, so the run never goes elsewhere.
    """
    if host_project and request.project and request.project != host_project:
        msg = f"This job may write only to the project {host_project}: leave project empty, or give {host_project}"
        raise RequestProblems.one(msg, "project")
    return host_project or request.project or str(getattr(train, "project_name", "") or "")
