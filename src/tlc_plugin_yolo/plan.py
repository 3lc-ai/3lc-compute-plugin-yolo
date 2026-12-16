# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""A YOLO job's plan: its tables, its task, its checkpoint and its project, decided before anything runs.

The check and the job plan the same way (:func:`plan_training`); the check answers with the plan's facts, and the
job makes what the plan says (:meth:`Plan.make`), reporting through its context as the trainer goes.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from tlc_plugin_sdk.request import TRY_AGAIN, WHEN, RequestProblems
from tlc_plugin_sdk.shared.tables import open_table, table_label
from tlc_plugin_sdk.shared.url_utils import name_of, stem_of

from tlc_plugin_yolo.models import load_trainer
from tlc_plugin_yolo.request import (
    INSTANCE_TASKS,
    TASKS,
    ULTRALYTICS_TASKS,
    YoloRequest,
    YoloRun,
    checkpoint_name,
)

if TYPE_CHECKING:
    from tlc_plugin_sdk.job_context import JobContext

    from tlc_plugin_yolo.models.yolo import YOLOModel

logger = logging.getLogger(__name__)

#: A task without instances (not in ``INSTANCE_TASKS``: classification) collects no instance embeddings.
NO_INSTANCES = {"instance_embeddings_dim": 0, "ground_truth_instance_embeddings": False}
#: What a person calls the label column an instance task trains on, and the types tlc's ``AnnotationHelper`` gives it.
LABEL_COLUMNS: Mapping[str, tuple[str, frozenset[str]]] = {
    "detection": ("box", frozenset({"bounding_boxes", "legacy_bounding_boxes"})),
    "segmentation": ("mask", frozenset({"segmentation"})),
    "pose": ("keypoint", frozenset({"keypoints"})),
    "obb": ("oriented box", frozenset({"oriented_bounding_boxes"})),
}
#: The counts a sentence spells out; a larger count is written in digits.
COUNTS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
#: What a job that ran out of memory asks a person to do.
SMALLER = "lower Batch Size or Image Size, or choose a smaller model size"
#: The decimals a metric card shows.
METRIC_DECIMALS = 4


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

    @property
    def doing(self) -> str:
        """What the job does, as its sentences start."""
        return "Collection" if self.request.mode == "collect" else "Training"

    def make(self, ctx: JobContext) -> None:
        """Train or collect as planned, reporting through ``ctx`` as the trainer goes.

        The run is the job's result and its ``run`` output as soon as the integration makes it. A failure says what
        the run kept, then fails the job with a sentence while the error is handled, so the error is the failure's
        cause; a stop marks the run cancelled and says what it kept. A job that ends records on the run the request
        it ran (``3LC/form``), with the tables' resolved revisions.
        """
        report = _Report(ctx, self.request)
        work = self.trainer.collect if self.request.mode == "collect" else self.trainer.train
        try:
            outcome = work(self, ctx.project_root_url, report.callbacks)
        except Exception as error:
            logger.exception("%s failed", self.doing)
            if report.run is not None:
                ctx.output("summary", self.summary(report, failed=True))
            if "out of memory" in str(error).lower():
                ctx.fail(f"{self.doing} ran out of memory: {SMALLER}")
            ctx.fail(f"{self.doing} failed: {TRY_AGAIN}")
        report.found(outcome.run)
        if ctx.cancelled:
            if report.run is not None:
                try:
                    report.run.set_status_cancelled()
                except Exception:
                    logger.warning("Could not mark the stopped run cancelled", exc_info=True)
                ctx.output("summary", self.summary(report, stopped=True))
            return
        ctx.progress(percent=100.0, label="Done")
        if report.run is not None:
            try:
                report.run.set_parameters({"3LC/form": self.form()})
            except Exception:
                logger.warning("Could not record the request on the run", exc_info=True)
            url = str(report.run.url)
            ctx.output("run", YoloRun(url=url, name=name_of(url), metrics=outcome.metrics))
        ctx.output("summary", self.summary(report))

    def form(self) -> dict[str, Any]:
        """The request the job ran, as the run records it: the fields its mode uses, on the tables' revisions."""
        unused = set()
        for name, info in YoloRequest.model_fields.items():
            when = info.json_schema_extra.get(WHEN, {}) if isinstance(info.json_schema_extra, dict) else {}
            if self.request.mode not in when.get("mode", [self.request.mode]):
                unused.add(name)
        form = self.request.model_dump(mode="json", exclude={"config_id", *unused})
        form["train_table_url"] = str(self.train.url)
        form["val_table_url"] = str(self.val.url) if self.val is not None else ""
        form["use_latest"] = False
        return form

    def summary(self, report: _Report, *, stopped: bool = False, failed: bool = False) -> dict[str, Any]:
        """The job's summary: what it trained or collected, or how far it got before a stop or a failure."""
        epochs, total = report.epochs, self.request.epochs
        model, table = stem_of(self.checkpoint), table_label(str(self.train.url))
        details: dict[str, Any] = {}
        if report.run is not None:
            details["run"] = name_of(str(report.run.url))
        if self.request.mode == "collect":
            if stopped or failed:
                message = f"Collection {'failed' if failed else 'stopped'}; the run keeps what it collected."
            else:
                val = self.val if self.val is not None and str(self.val.url) != str(self.train.url) else None
                on = f"{table} and {table_label(str(val.url))}" if val is not None else table
                message = f"Collected 3LC metrics with {model} on {on}."
        else:
            details["epochs"] = f"{epochs} of {total}"
            ended = "failed" if failed else "stopped"
            if (stopped or failed) and epochs:
                message = f"Training {ended} after epoch {epochs} of {total}; the run keeps what it collected."
            elif stopped or failed:
                message = f"Training {ended} before its first epoch ended."
            else:
                length = (
                    f"{epochs} epoch{'' if epochs == 1 else 's'}" if epochs == total else f"{epochs} of {total} epochs"
                )
                message = f"Trained {model} on {table} for {length}."
        return {"message": message, "details": {**details, **self.facts()}}


def labels_task(table: Any) -> str:
    """The task a table's labels show, or ``""`` when they show none YOLO trains."""
    from tlc_plugin_sdk.shared.modality import detect_modality_from_table

    modality = detect_modality_from_table(table).modality
    return modality if modality in TASKS else ""


def plan_training(request: YoloRequest, host_project: str = "") -> Plan:
    """What ``request`` runs: the model library loaded, its tables opened, the task, checkpoint and project.

    Args:
        request: The validated request.
        host_project: The project the host names in the run body (``project_name``), which a request may not move
            the run away from; the check has none.

    Raises:
        RequestProblems: When the trainer can't load on this worker, a table or its latest revision can't be opened,
            the task can't be decided, a table has several label columns of the task's kind or labels without class
            names, a training that collects no 3LC metrics asks for some, the family has no checkpoint for the task,
            or the run would go into another project than the host's.

    """
    trainer = load_trainer()
    train = open_table(request.train_table_url, "train_table_url")
    project = _project(request, host_project, train)
    val = open_table(request.val_table_url, "val_table_url") if request.val_table_url else None
    if request.use_latest:
        train = _latest(train, "train_table_url")
        val = _latest(val, "val_table_url") if val is not None else None
    labels = labels_task(train)
    task = _task(request, labels)
    if task:
        _labels_readable(train, task, "train_table_url")
        if val is not None:
            _labels_readable(val, task, "val_table_url")
    if task and task not in INSTANCE_TASKS:
        request = request.model_copy(update=NO_INSTANCES)
    _collects_nothing(request)
    named = checkpoint_name(request.model_family, request.model_size, task) if task else ""
    if not named and not request.pretrained_model_url:
        msg = "YOLOv5u has only detection checkpoints: choose YOLOv8 or YOLO11"
        raise RequestProblems.one(msg, "model_family")
    return Plan(request, trainer, train, val, labels, task, named, project)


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


def _labels_readable(table: Any, task: str, field: str) -> None:
    """Refuse a table whose labels YOLO can't read for ``task``, found the way the job finds them.

    The integration's own resolution decides, with no label column named, as the trainer names none: an instance
    task reads one label column of its kind, and every task needs the labels' class names. A table the resolution
    refuses for another reason is the job's to report, as it starts.
    """
    from tlc_ultralytics.utils.dataset import (
        get_value_map_from_table,
        resolve_annotation_label_path,
        resolve_classification_label_column,
    )

    ultralytics_task = ULTRALYTICS_TASKS[task]
    try:
        if task == "classification":
            path = resolve_classification_label_column(table, None)
        else:
            path = resolve_annotation_label_path(table, None, ultralytics_task)
    except ValueError as error:
        logger.info("Could not find the label column of %s: %s", table.url, error)
        if task in LABEL_COLUMNS:
            noun, kinds = LABEL_COLUMNS[task]
            columns = [name for name in table.columns if _annotation_type(table, name) in kinds]
            if len(columns) > 1:
                count = COUNTS[len(columns)] if len(columns) < len(COUNTS) else str(len(columns))
                names = f"{', '.join(columns[:-1])} and {columns[-1]}"
                msg = (
                    f"The table has {count} {noun} columns, {names}, and YOLO trains on one: "
                    f"choose a table with one {noun} column"
                )
                raise RequestProblems.one(msg, field) from None
        return
    try:
        classes = get_value_map_from_table(table, path, ultralytics_task)
    except ValueError as error:  # Pose and obb raise for labels without a value map; the other tasks answer None.
        logger.info("Could not read the class names of %s: %s", table.url, error)
        classes = None
    if classes is None:
        msg = "The labels have no class names: choose a table whose label column names its classes"
        raise RequestProblems.one(msg, field)


def _collects_nothing(request: YoloRequest) -> None:
    """Refuse a training that collects no 3LC metrics but asks for some, which the integration refuses once it starts.

    The request is the plan's, with the instance embedding fields of a task without instances turned off: they are
    the page's hidden fields then, and ask for nothing.
    """
    if not request.collection_disable:
        return
    changes = [
        change
        for change, asked in (
            ("set Image Embeddings to Disabled", request.image_embeddings_dim != 0),
            ("set Instance Embeddings to 0", request.instance_embeddings_dim != 0),
            ("empty Collection Start Epoch", request.collection_epoch_start is not None),
            ("turn off Collect metrics on the validation table only", request.collection_val_only),
        )
        if asked
    ]
    if changes:
        listed = changes[0] if len(changes) == 1 else f"{', '.join(changes[:-1])} and {changes[-1]}"
        msg = f"Nothing is collected with it on: {listed}, or turn it off"
        raise RequestProblems.one(msg, "collection_disable")


def _annotation_type(table: Any, column: str) -> str:
    """The annotation type tlc gives a top-level column, or ``""`` for a column that isn't one."""
    import tlc

    try:
        return tlc.helpers.AnnotationHelper.get(table, column).type.value
    except ValueError:
        return ""


def _project(request: YoloRequest, host_project: str, train: Any) -> str:
    """The request's project, else the train table's, as the check shows it; the host's for a table in none.

    The host names a project when it authorized the job for one (a temporary GPU, whose tables are in it): a request
    that names another is refused, so the run never goes elsewhere. A project the host fills in for a request that
    names none, such as the one a page was opened from, leaves the run in its table's project. The table is the one
    the request gives, never its latest revision, which may be in a project the host did not authorize.
    """
    if host_project and request.project and request.project != host_project:
        msg = f"This job may write only to the project {host_project}: leave project empty, or give {host_project}"
        raise RequestProblems.one(msg, "project")
    return request.project or str(getattr(train, "project_name", "") or "") or host_project


class _Report:
    """What the trainer tells the job, reported through ``ctx`` as it comes: the run, progress, metrics and lines.

    The job list draws them: progress with its timing, a metric card per validation metric, and the latest line.
    """

    def __init__(self, ctx: JobContext, request: YoloRequest) -> None:
        self.ctx = ctx
        self.request = request
        self.run: Any = None
        self.epochs = 0  #: The epochs ended so far.
        self._metrics: dict[str, Any] = {}
        self._started = self._epoch_started = time.monotonic()
        self._epoch_times: list[float] = []
        self.callbacks = {
            "on_run": self.found,
            "on_status": ctx.log,
            "on_epoch": self.epoch,
            "is_cancelled": lambda: ctx.cancelled,
        }

    def found(self, run: Any) -> None:
        """The integration's run: the job's result and its ``run`` output, the first time it is seen.

        The host names a job after the run its result opens, so the job then gives its title again, with the run's
        name in it: the preset's name, the checkpoint and the mode stay on the job's card.
        """
        if run is None or (self.run is not None and str(self.run.url) == str(run.url)):
            return
        self.run = run
        url = str(run.url)
        self.ctx.result(url)
        self.ctx.output("run", YoloRun(url=url, name=name_of(url)))
        named = self.request.model_copy(update={"run": name_of(url)})
        self.ctx.output("title", named.title()[:200])

    def epoch(self, epoch: int, total: int, metrics: dict[str, Any]) -> None:
        """A batch (its metrics carry a ``phase``) or an epoch's end, with the epoch's metrics."""
        self._metrics.update(metrics)
        merged = dict(self._metrics)
        if "phase" not in metrics:
            now = time.monotonic()
            self._epoch_times.append(now - self._epoch_started)
            self._epoch_started = now
            self.epochs = epoch
            for name, value in metrics.items():
                if isinstance(value, float) and math.isfinite(value):
                    self.ctx.metric(name.removeprefix("metrics/"), round(value, METRIC_DECIMALS))
        timing = self._timing(epoch, total)
        batch, batches = merged.get("batch", 0), merged.get("total_batches", 0)
        if merged.get("phase") == "collect":
            percent = max(0.0, min(100.0, batch / batches * 100)) if batches else 0.0
            label = f"Collecting batch {batch}/{batches}" if batch and batches else "Collecting..."
            steps = {
                "elapsed_s": timing.get("elapsed_s"),
                "eta_s": timing.get("eta_s"),
                "avg_step_s": timing.get("avg_epoch_s"),
                "step_label": "epoch",
            }
            self.ctx.progress(percent=round(percent, 1), label=label, timing=steps)
            return
        from tlc_plugin_sdk.shared.generic_job import epoch_progress

        progress = {"epoch": epoch, "total_epochs": total, "batch_frac": batch / batches if batches else 0.0}
        generic = epoch_progress({**progress, "timing": timing}, step_label="epoch")
        if generic:
            self.ctx.progress(
                percent=float(generic.get("percent", 0)),
                label=str(generic.get("label", "")),
                timing=generic.get("timing"),
            )

    def _timing(self, epoch: int, total: int) -> dict[str, Any]:
        timing: dict[str, Any] = {"elapsed_s": round(time.monotonic() - self._started, 1)}
        if self._epoch_times:
            average = sum(self._epoch_times) / len(self._epoch_times)
            timing["avg_epoch_s"] = round(average, 1)
            timing["eta_s"] = round(average * (total - epoch), 1) if total > epoch else 0
        return timing
