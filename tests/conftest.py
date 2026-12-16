# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""The plugin on fakes of the Ultralytics integration and of ``tlc``, for tests that harness it as a worker does.

The integration is the plugin's ``[yolo]`` extra, which CI does not install, and ``tlc`` needs an API key to
import. The fakes record what the plugin hands them: the checkpoint and task ``YOLO`` is made with, the
arguments of its ``train`` or ``collect``, the integration's ``Settings``, and what the run is given.
"""

from __future__ import annotations

import importlib
import os
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from tlc_plugin_sdk.shared import modality

from tlc_plugin_yolo import models
from tlc_plugin_yolo.request import YoloRequest

PLUGIN_DIR = Path(__file__).resolve().parents[1] / "src" / "tlc_plugin_yolo"
#: The fields only training uses, as the model says: Collect drops them, and the page shows them in Train only.
TRAIN_ONLY = frozenset(
    name
    for name, prop in YoloRequest.model_json_schema()["properties"].items()
    if prop.get("when") == {"mode": ["train"]}
)
TRAIN = "s3://bucket/root/Pets/datasets/pets/tables/train"
VAL = "s3://bucket/root/Pets/datasets/pets/tables/val"
CLASSES = "s3://bucket/root/Pets/datasets/breeds/tables/train"
RUN = "s3://bucket/root/Pets/runs/run-1"
# What the page starts for a training on TRAIN and VAL with every other field as it starts: number fields as numbers
# (an empty one left out), selects and text as text, checkboxes as booleans, and the host's copies of 3LC Project and
# Run Name.
PAGE_BODY: dict[str, Any] = {
    "train_table_url": TRAIN,
    "val_table_url": VAL,
    "use_latest": False,
    "task": "",
    "mode": "train",
    "model_family": "yolov8",
    "model_size": "nano",
    "pretrained_model_url": "",
    "copy_model_to_run": True,
    "epochs": 50,
    "batch": 16,
    "imgsz": 640,
    "workers": 8,
    "lr0": 0.01,
    "lrf": 0.01,
    "optimizer": "auto",
    "patience": 50,
    "device": "",
    "extra_args": "",
    "project": "",
    "run": "",
    "image_embeddings_dim": "2",
    "image_embeddings_reducer": "umap",
    "conf_thres": 0.1,
    "max_det": 300,
    "collection_epoch_interval": 1,
    "instance_embeddings_dim": 2,
    "instance_embeddings_reducer": "umap",
    "collect_loss": False,
    "sampling_weights": False,
    "exclude_zero_weight_training": False,
    "exclude_zero_weight_collection": False,
    "collection_disable": False,
    "collection_val_only": False,
    "ground_truth_instance_embeddings": True,
    "config_id": "",
    "project_name": "",
    "run_name": "",
}


@dataclass
class Run:
    """A 3LC run as the integration makes it: the plugin records parameters and a stop on it."""

    url: str
    parameters: dict[str, Any] = field(default_factory=dict)
    status: str = "running"

    def set_parameters(self, values: dict[str, Any]) -> None:
        self.parameters.update(values)

    def set_status_cancelled(self) -> None:
        self.status = "cancelled"


@dataclass
class Table:
    url: str
    project_name: str
    newest: str | BaseException
    task: str  #: The task its labels show; ``""`` for labels YOLO doesn't train.
    rows: int = 10
    annotations: dict[str, str] = field(default_factory=dict)  #: Its annotation columns, with the type tlc gives each.
    classes: bool = True  #: Its labels name their classes.
    newest_project: str = ""  #: The project its newest revision is in.

    @property
    def columns(self) -> list[str]:
        return ["image", *self.annotations]

    def __len__(self) -> int:
        return self.rows

    def latest(self) -> Table:
        if isinstance(self.newest, BaseException):
            raise self.newest
        return replace(self, url=self.newest, project_name=self.newest_project)


@dataclass
class Ultralytics:
    """What the fakes were handed, and how they behave.

    Attributes:
        home: The home folder the plugin writes under (its store, checkpoints and outputs).
        yolo: One entry per ``YOLO(...)``: ``model``, ``task``, and ``train`` or ``collect`` with their arguments.
        settings: The keyword arguments of each ``Settings(...)``.
        run: The run the integration makes.
        active: The run ``tlc.active_run()`` answers: the integration's, from the start of a collection on.
        trainer: The trainer of the last training, as Ultralytics hands it to the callbacks.
        tables: The tables there are, by URL, with the task their labels show (``""`` for none).
        latest: The newest revision of a table, by URL, or what finding it raises.
        annotations: A table's annotation columns, by URL, with the type tlc gives each; the integration can't
            choose a label column among more than one, whatever their types.
        nameless: The tables whose labels name no classes.
        best: Training leaves a ``best.pt``.
        results: What a finished training answers (``results_dict``), its final metrics.
        project: The project every table is in, but those ``projects`` names.
        projects: The project of a table, by URL, for one in another than ``project``.
        between_batches: Called after each batch, e.g. to stop the job part-way.
        failure: Raised by ``train`` or ``collect`` after the first batch.
    """

    home: Path
    yolo: list[dict[str, Any]] = field(default_factory=list)
    settings: list[dict[str, Any]] = field(default_factory=list)
    run: Run = field(default_factory=lambda: Run(RUN))
    active: Run | None = None
    trainer: Any = None
    tables: dict[str, str] = field(
        default_factory=lambda: {TRAIN: "detection", VAL: "detection", CLASSES: "classification"}
    )
    latest: dict[str, str | BaseException] = field(default_factory=dict)
    annotations: dict[str, dict[str, str]] = field(default_factory=dict)
    nameless: set[str] = field(default_factory=set)
    best: bool = False
    results: dict[str, Any] = field(default_factory=lambda: {"metrics/mAP50(B)": 0.5})
    project: str = "Pets"
    projects: dict[str, str] = field(default_factory=dict)
    between_batches: Any = None
    failure: BaseException | None = None

    def open_table(self, url: str) -> Table:
        if url not in self.tables:
            message = f"No table at {url}"
            raise FileNotFoundError(message)
        newest = self.latest.get(url, url)
        return Table(
            url,
            self.projects.get(url, self.project),
            newest,
            self.tables[url],
            annotations=self.annotations.get(url, {}),
            classes=url not in self.nameless,
            newest_project=self.projects.get(newest, self.project) if isinstance(newest, str) else "",
        )

    @property
    def jobs(self) -> Path:
        """Where Ultralytics' output folders go on the worker."""
        return self.home / ".3lc-training" / "yolo" / "jobs"


def _seen(kwargs: dict[str, Any]) -> dict[str, Any]:
    """A call's arguments as the test compares them: tables by URL, ``Settings`` by its arguments."""
    seen = dict(kwargs)
    seen["tables"] = {split: table.url for split, table in kwargs["tables"].items()}
    seen["settings"] = dict(vars(kwargs["settings"]))
    seen.pop("progress_callback", None)
    return seen


def _integration(world: Ultralytics) -> tuple[ModuleType, ModuleType]:
    def batches(callback: Any, holder: Any) -> None:
        for batch in range(2):
            holder.batch_i = batch
            callback(holder)
            if world.between_batches is not None:
                world.between_batches()
            if world.failure is not None:
                raise world.failure

    class YOLO:
        def __init__(self, model: str, task: str | None = None) -> None:
            self.calls: dict[str, Any] = {"model": model, "task": task}
            world.yolo.append(self.calls)
            self.callbacks: dict[str, Any] = {}

        def add_callback(self, event: str, callback: Any) -> None:
            self.callbacks[event] = callback

        def train(self, **kwargs: Any) -> Any:
            self.calls["train"] = _seen(kwargs)
            output = Path(kwargs["project"]) / kwargs["name"]
            output.mkdir(parents=True, exist_ok=True)
            self.trainer = world.trainer = SimpleNamespace(
                _run=world.run,
                _settings=kwargs["settings"],
                save_dir=output,
                nb=2,
                batch_i=0,
                stop=False,
                metrics={},
                loss_items=None,
            )
            if world.best:
                (output / "weights").mkdir()
                self.trainer.best = output / "weights" / "best.pt"
                self.trainer.best.write_bytes(b"best")
            self.callbacks["on_train_start"](self.trainer)
            for _ in range(kwargs["epochs"]):
                batches(self.callbacks["on_train_batch_end"], self.trainer)
                self.callbacks["on_train_epoch_end"](self.trainer)
                self.trainer.metrics = {"metrics/mAP50(B)": 0.5}
                self.callbacks["on_fit_epoch_end"](self.trainer)
                if self.trainer.stop:
                    break
            return SimpleNamespace(results_dict=dict(world.results))

        def collect(self, **kwargs: Any) -> None:
            self.calls["collect"] = _seen(kwargs)
            world.active = world.run
            validator = SimpleNamespace(_run=world.run, _current_split="train", dataloader=[1, 2], batch_i=None)
            self.callbacks["on_val_start"](validator)
            batches(self.callbacks["on_val_batch_end"], validator)
            self.tlc_run = world.run

    def settings(**kwargs: Any) -> SimpleNamespace:
        world.settings.append(kwargs)
        return SimpleNamespace(**kwargs)

    integration = ModuleType("tlc_ultralytics")
    vars(integration)["YOLO"] = YOLO
    settings_module = ModuleType("tlc_ultralytics.settings")
    vars(settings_module)["Settings"] = settings
    return integration, settings_module


def _labels() -> ModuleType:
    """The integration's label resolution: one annotation column, and the labels' class names."""

    def resolve_annotation_label_path(table: Table, label_column_name: str | None, task: str) -> str:
        if len(table.annotations) > 1:
            message = f"Multiple annotation columns found in table: {', '.join(table.annotations)}"
            raise ValueError(message)
        return "bbs.instances_additional_data.label"

    def resolve_classification_label_column(table: Table, label_column_name: str | None = None) -> str:
        return "label"

    def get_value_map_from_table(table: Table, label_column_name: str, task: str) -> dict[int, str] | None:
        if table.classes:
            return {0: "cat"}
        if task in {"pose", "obb"}:
            message = "Failed to get value map from table"
            raise ValueError(message)
        return None

    dataset = ModuleType("tlc_ultralytics.utils.dataset")
    vars(dataset).update(
        resolve_annotation_label_path=resolve_annotation_label_path,
        resolve_classification_label_column=resolve_classification_label_column,
        get_value_map_from_table=get_value_map_from_table,
    )
    return dataset


def _annotation(table: Table, column: str) -> SimpleNamespace:
    """``AnnotationHelper.get``: the column's annotation type, or ``ValueError`` for a column that isn't one."""
    if column not in table.annotations:
        message = f"Column '{column}' is not an annotation column"
        raise ValueError(message)
    return SimpleNamespace(name=column, type=SimpleNamespace(value=table.annotations[column]))


def _tlc(world: Ultralytics) -> ModuleType:
    def to_absolute(url: str) -> str:
        # As tlc's own: a relative path, "~/..." included, is taken from the working folder.
        return url if "://" in url or os.path.isabs(url) else os.path.join(os.getcwd(), url)

    def close() -> None:
        world.active = None

    tlc = ModuleType("tlc")
    vars(tlc).update(
        Table=SimpleNamespace(from_url=world.open_table),
        Url=lambda url: SimpleNamespace(to_absolute=lambda: to_absolute(str(url))),
        active_run=lambda: world.active,
        close=close,
        helpers=SimpleNamespace(AnnotationHelper=SimpleNamespace(get=_annotation)),
    )
    return tlc


def _downloads() -> ModuleType:
    def attempt_download_asset(path: str) -> str:
        Path(path).write_bytes(b"checkpoint")
        return path

    downloads = ModuleType("ultralytics.utils.downloads")
    vars(downloads)["attempt_download_asset"] = attempt_download_asset
    return downloads


@pytest.fixture
def ultralytics(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Ultralytics:
    """The fakes in place, the plugin's trainer loaded on them, and the plugin's home (its presets) in ``tmp_path``."""
    world = Ultralytics(tmp_path / "home")
    monkeypatch.setattr(Path, "home", lambda: world.home)
    integration, settings = _integration(world)
    monkeypatch.setitem(sys.modules, "tlc", _tlc(world))
    monkeypatch.setitem(sys.modules, "tlc_ultralytics", integration)
    monkeypatch.setitem(sys.modules, "tlc_ultralytics.settings", settings)
    monkeypatch.setitem(sys.modules, "tlc_ultralytics.utils.dataset", _labels())
    monkeypatch.setitem(sys.modules, "ultralytics.utils.downloads", _downloads())
    # The labels' task, as the SDK reads it from a table's schema.
    monkeypatch.setattr(modality, "detect_modality_from_table", lambda table: SimpleNamespace(modality=table.task))
    # The trainer's module imports the integration as it loads, so it is loaded again on the fakes, and unloaded
    # afterwards.
    monkeypatch.setitem(sys.modules, "tlc_plugin_yolo.models.yolo", None)
    monkeypatch.delitem(sys.modules, "tlc_plugin_yolo.models.yolo")
    monkeypatch.setattr(models, "yolo", None, raising=False)
    monkeypatch.delattr(models, "yolo")
    importlib.import_module("tlc_plugin_yolo.models.yolo")
    return world
