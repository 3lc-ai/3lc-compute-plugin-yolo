# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""What a YOLO job runs with: the run body, the check's request and the MCP tool's arguments, in one model."""

from __future__ import annotations

import contextlib
import math
import re
from collections.abc import Mapping
from typing import Any, ClassVar, Literal, get_args

from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator
from tlc_plugin_sdk.request import RunRequest
from tlc_plugin_sdk.shared.tables import table_label
from tlc_plugin_sdk.shared.url_utils import stem_of

Mode = Literal["train", "collect"]
MODES: frozenset[str] = frozenset(get_args(Mode))
#: The tasks YOLO trains, as 3LC's labels name them.
Task = Literal["detection", "segmentation", "classification", "pose", "obb"]
TASKS: tuple[str, ...] = get_args(Task)
#: Ultralytics' name for each task, as ``YOLO(task=...)`` takes it.
#: A saved preset's id: the name of its file in the preset store, so it names no file outside it.
PRESET_ID = re.compile(r"[\w-]+")

ULTRALYTICS_TASKS: Mapping[str, str] = {
    "detection": "detect",
    "segmentation": "segment",
    "classification": "classify",
    "pose": "pose",
    "obb": "obb",
}
#: The suffix of a task's checkpoints in YOLOv8 and YOLO11.
TASK_SUFFIXES: Mapping[str, str] = {
    "detection": "",
    "segmentation": "-seg",
    "classification": "-cls",
    "pose": "-pose",
    "obb": "-obb",
}
#: The tasks whose labels are instances (boxes, masks, keypoints): the instance embedding fields are theirs.
INSTANCE_TASKS: frozenset[str] = frozenset(TASKS) - {"classification"}
Family = Literal["yolov5u", "yolov8", "yolo11"]
Size = Literal["nano", "small", "medium", "large", "extra-large"]
#: The letter of a size in a checkpoint's name.
SIZE_LETTERS: Mapping[str, str] = {"nano": "n", "small": "s", "medium": "m", "large": "l", "extra-large": "x"}
#: The most dimensions PCA reduces instance embeddings to.
PCA_MAX_DIM = 512
#: The fields only training uses; Collect runs the checkpoint once and drops them. Every other field is both modes'.
FIELD_MODES: Mapping[str, frozenset[str]] = dict.fromkeys(
    (
        "epochs",
        "lr0",
        "lrf",
        "optimizer",
        "patience",
        "workers",
        "copy_model_to_run",
        "extra_args",
        "exclude_zero_weight_training",
        "collection_val_only",
        "collection_disable",
        "collection_epoch_start",
        "collection_epoch_interval",
    ),
    frozenset({"train"}),
)


def checkpoint_name(family: str, size: str, task: str) -> str:
    """The name Ultralytics publishes a family's pretrained checkpoint under, for a size and a task.

    YOLOv8 and YOLO11 add the task's suffix (``yolo11s-seg.pt``); YOLOv5u has detection checkpoints only, with the
    u after the size (``yolov5su.pt``), and no name for another task (``""``).
    """
    letter = SIZE_LETTERS[size]
    if family == "yolov5u":
        return f"yolov5{letter}u.pt" if task == "detection" else ""
    return f"{family}{letter}{TASK_SUFFIXES[task]}.pt"


#: Every pretrained checkpoint a family, a size and a task name, and those three for each.
CHECKPOINTS: Mapping[str, tuple[str, str, str]] = {
    name: (family, size, task)
    for family in get_args(Family)
    for size in get_args(Size)
    for task in TASKS
    if (name := checkpoint_name(family, size, task))
}


def extra_arguments(text: str) -> dict[str, bool | int | float | str]:
    """Ultralytics arguments typed as ``key=value`` pairs, in order: true and false, numbers, else text."""
    parsed: dict[str, bool | int | float | str] = {}
    for token in text.split():
        key, separator, value = token.partition("=")
        if not separator or not key:
            continue
        if value.lower() in {"true", "false"}:
            parsed[key] = value.lower() == "true"
            continue
        try:
            parsed[key] = int(value)
            continue
        except ValueError:
            pass
        try:
            number = float(value)
        except ValueError:
            number = math.nan
        parsed[key] = number if math.isfinite(number) else value
    return parsed


class YoloRun(BaseModel):
    """The 3LC run a YOLO job made."""

    url: str = Field(description="The run's URL")
    name: str = Field(description="The run's name")
    metrics: dict[str, float] = Field(
        default_factory=dict,
        description="train: the final validation metrics, by Ultralytics' names, once training has ended",
    )


class YoloRequest(RunRequest):
    """Train an Ultralytics YOLO model on 3LC tables, or collect 3LC metrics with one without training.

    Modes: train fine-tunes a pretrained checkpoint on train_table_url for epochs passes, validating on val_table_url
    after each (without one it trains without validation), and collects per-sample metrics and embeddings into a new
    3LC run; collect runs the checkpoint once over the tables and collects the same metrics into a new run. Fields
    whose description starts with "train:" are training's and ignored by collect. The task (detection,
    segmentation, classification, pose or obb) is the one the train table's labels show; set task only for a table
    whose labels show none. The checkpoint is Ultralytics' pretrained model_family in model_size for that task, or
    the file pretrained_model_url names. The instance embedding fields are ignored for classification. Training
    takes a GPU and can take hours. The job reports the run as `run` as soon as it exists, with its final
    validation metrics once training has ended.
    """

    tool: ClassVar[str] = "train_yolo"
    tool_title: ClassVar[str] = "Train or evaluate an Ultralytics YOLO model"
    outputs: ClassVar[Mapping[str, Any]] = {"run": YoloRun}

    train_table_url: str = Field(
        min_length=1, description="The 3LC table to train on, or to collect metrics on; its labels decide the task"
    )
    val_table_url: str = Field(
        "",
        description="A 3LC table to validate on after each epoch, or to collect metrics on as well; empty: train "
        "without validation",
    )
    use_latest: bool = Field(
        False, description="Use each table's latest revision when the job starts, instead of the revision given"
    )
    mode: Mode = Field("train", description="What to do; see the modes above")
    task: Literal["", Task] = Field(
        "",
        description="Only for a train table whose labels show no task: the task to train; another task than the "
        "labels' is refused. Empty: the labels' task",
    )
    model_family: Family = Field(
        "yolov8", description="The Ultralytics models to start from; yolov5u has detection checkpoints only"
    )
    model_size: Size = Field(
        "nano", description="The model's size: a larger one is more accurate, and slower and needs more memory"
    )
    pretrained_model_url: str = Field(
        "",
        description="A checkpoint file (.pt) to start from in place of model_family and model_size: a path on the "
        "machine the job runs on, or a bucket URL",
    )
    copy_model_to_run: bool = Field(
        True,
        description="train: copy the best weights into the run's folder; otherwise the run names them where they "
        "were written, on the machine that trained",
    )
    workers: int = Field(8, ge=0, le=32, description="train: data loader processes; 0 loads in the training process")
    epochs: int = Field(50, ge=1, le=1000, description="train: how many passes over the train table")
    batch: int = Field(16, ge=1, le=512, description="Images per batch")
    imgsz: int = Field(
        640, ge=32, le=8192, description="The image size in pixels: each image is scaled so its longer side is this"
    )
    lr0: float = Field(0.01, ge=0.0001, le=1.0, description="train: the initial learning rate")
    lrf: float = Field(0.01, ge=0.0001, le=1.0, description="train: the final learning rate, as a fraction of lr0")
    optimizer: Literal["auto", "SGD", "Adam", "AdamW"] = Field(
        "auto", description="train: the optimizer; auto chooses one for the length of the training"
    )
    patience: int = Field(
        50, ge=0, le=500, description="train: stop after this many epochs without improvement; 0 never stops early"
    )
    device: str = Field(
        "", description="The device to run on: empty picks one; cpu, mps, a GPU's number (0), or several (0,1)"
    )
    extra_args: dict[str, bool | int | float | str] = Field(
        default_factory=dict,
        description='train: other Ultralytics training arguments by name, e.g. {"cos_lr": true, "weight_decay": '
        "0.0005}; each wins over the field of its name. Not imgsz: that is a field of its own",
    )
    image_embeddings_dim: Literal[0, 2, 3] = Field(
        2, description="The dimensions of each image's embedding to collect: 0 collects none"
    )
    image_embeddings_reducer: Literal["umap", "pacmap"] = Field(
        "umap", description="How image embeddings are reduced to those dimensions"
    )
    conf_thres: float = Field(0.1, ge=0.01, le=1.0, description="Collect predictions of at least this confidence")
    max_det: int = Field(300, ge=1, le=2000, description="The most predictions to collect per image")
    collect_loss: bool = Field(False, description="Collect each sample's loss")
    sampling_weights: bool = Field(False, description="Sample the train table's rows by their sample weights")
    exclude_zero_weight_training: bool = Field(
        False, description="train: leave rows of sample weight 0 out of training"
    )
    exclude_zero_weight_collection: bool = Field(
        False, description="Leave rows of sample weight 0 out of the collected metrics"
    )
    collection_disable: bool = Field(
        False,
        description="train: collect no 3LC metrics; it needs image_embeddings_dim and instance_embeddings_dim 0, "
        "collection_val_only off and collection_epoch_start empty",
    )
    collection_val_only: bool = Field(False, description="train: collect metrics on the validation table only")
    collection_epoch_start: int | None = Field(
        None,
        ge=1,
        le=1000,
        description="train: the first epoch after which metrics are collected; empty: only once training has ended",
    )
    collection_epoch_interval: int = Field(
        1, ge=1, le=100, description="train: collect metrics every this many epochs from collection_epoch_start"
    )
    instance_embeddings_reducer: Literal["umap", "pacmap", "pca"] = Field(
        "umap", description="How instance embeddings are reduced; pca reduces to any number of dimensions"
    )
    instance_embeddings_dim: int = Field(
        2,
        ge=0,
        le=PCA_MAX_DIM,
        description=f"The dimensions of each instance's (box's, mask's) embedding to collect: 0 collects none; 2 or "
        f"3, or up to {PCA_MAX_DIM} with pca",
    )
    ground_truth_instance_embeddings: bool = Field(
        True,
        validate_default=True,
        description="Collect embeddings of the labelled instances too; off when instance_embeddings_dim is 0",
    )
    project: str = Field("", description="The 3LC project the run goes into; empty: the train table's project")
    run: str = Field("", description="The run's name; empty: a new name")
    config_id: str = Field(
        "",
        description="The saved preset the page's form came from, whose last use the run records; leave it empty",
    )

    @model_validator(mode="before")
    @classmethod
    def _only_its_modes_fields(cls, data: object) -> object:
        if not isinstance(data, Mapping):
            return data
        mode = data.get("mode", cls.model_fields["mode"].default)
        if not isinstance(mode, str) or mode not in MODES:
            return data
        return {key: value for key, value in data.items() if mode in FIELD_MODES.get(key, MODES)}

    @field_validator("extra_args", mode="before")
    @classmethod
    def _typed_as_text(cls, value: object) -> object:
        # The page types them as text: "cos_lr=True weight_decay=0.0005".
        return extra_arguments(value) if isinstance(value, str) else value

    @field_validator("extra_args")
    @classmethod
    def _not_the_image_size(cls, value: dict[str, Any]) -> dict[str, Any]:
        # Compute resizes copied images to imgsz, so the image size has one home.
        if "imgsz" in value:
            msg = "Set Image Size in its own field"
            raise ValueError(msg)
        return value

    @field_validator("image_embeddings_dim", mode="before")
    @classmethod
    def _a_number(cls, value: object) -> object:
        # The page's select sends its value as text.
        if isinstance(value, str):
            try:
                return int(value)
            except ValueError:
                return value
        return value

    @field_validator("instance_embeddings_dim")
    @classmethod
    def _two_or_three_unless_pca(cls, value: int, info: ValidationInfo) -> int:
        if value not in (0, 2, 3) and info.data.get("instance_embeddings_reducer") != "pca":
            msg = "Give 0, 2 or 3, or choose PCA as the reducer for other dimensions"
            raise ValueError(msg)
        return value

    @field_validator("config_id")
    @classmethod
    def _a_presets_id(cls, value: str) -> str:
        if value and not PRESET_ID.fullmatch(value):
            msg = "This is not the id of a saved preset: leave it empty"
            raise ValueError(msg)
        return value

    @field_validator("ground_truth_instance_embeddings")
    @classmethod
    def _only_with_instance_embeddings(cls, value: bool, info: ValidationInfo) -> bool:
        return value and info.data.get("instance_embeddings_dim") != 0

    def model_label(self) -> str:
        """The checkpoint by family and size (``yolo11s``), or the pretrained file's name."""
        if self.pretrained_model_url:
            return stem_of(self.pretrained_model_url)
        return checkpoint_name(self.model_family, self.model_size, "detection").removesuffix(".pt")

    def preset_name(self) -> str:
        """The name of the saved preset ``config_id`` names; empty when there is none, or it can't be read here."""
        if not self.config_id:
            return ""
        from tlc_plugin_yolo.project_store import ProjectStore

        with contextlib.suppress(Exception):
            preset = ProjectStore().get_project(self.config_id)
            return preset.name if preset else ""
        return ""

    def title(self) -> str:
        """The preset's name when there is one, the run's name or the train table's, the checkpoint, the task when
        set, and the mode."""
        parts = [
            self.preset_name(),
            self.run or table_label(self.train_table_url),
            self.model_label(),
            self.task,
            "Collect" if self.mode == "collect" else "Train",
        ]
        return " · ".join(part for part in parts if part)
