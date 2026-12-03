# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""Restore a training form from recorded settings against the installed trainer's defaults."""

import math
import re
from functools import lru_cache
from importlib.metadata import distribution
from pathlib import PurePosixPath

from pydantic import Field

from tlc_plugin_yolo.configuration import ClosedModel, Configuration, Parameters, Text, extra_arguments
from tlc_plugin_yolo.fields import CHECKPOINT_SIZES, TASKS, model_fields


class Replay(ClosedModel):
    """Repeat a recorded run with only the changes requested for this job."""

    source_run_url: str = Field(min_length=1, max_length=4096, description="URL of the recorded 3LC training run.")
    run_name: Text = Field(default="", description="Optional new run name. Empty generates a fresh name.")
    changes: dict = Field(
        default_factory=dict,
        max_length=64,
        description=(
            "Only requested changes. model_size accepts nano, small, medium, large or extra-large. "
            "Other keys are native YOLO fields or trainer options. Omit to inherit the source settings."
        ),
    )


@lru_cache(maxsize=1)
def trainer_defaults() -> dict:
    import yaml

    return yaml.safe_load(distribution("ultralytics").locate_file("ultralytics/cfg/default.yaml").read_text())


# Placement, files and invocation belong to the new training job. Never inherit a local path,
# resume another job, or forward inference/export-only options as training settings.
_INVOCATION = frozenset([
    "task",
    "mode",
    "model",
    "data",
    "device",
    "project",
    "name",
    "exist_ok",
    "resume",
    "cfg",
    "save_dir",
    "source",
    "tracker",
    "format",
    "pretrained_model_url",
    "save_txt",
    "show",
    "show_labels",
    "show_conf",
    "show_boxes",
    "visualize",
    "embed",
    "vid_stride",
    "stream_buffer",
    "save_frames",
    "save_crop",
    "line_width",
    "show_conf",
    "keras",
    "optimize",
    "int8",
    "dynamic",
    "simplify",
    "opset",
    "workspace",
    "nms",
    "dnn",
])


def retraining_form(parameters: dict, run_name: str, changes: dict, *, defaults: dict | None = None) -> dict:
    defaults = trainer_defaults() if defaults is None else defaults
    saved = parameters.get("3LC/form") or {}
    native = dict(saved.get("params", {}))
    # A recorded form is the invocation. Optimizer auto-tuning and other trainer
    # updates can change the effective record after submission.
    has_form = isinstance(saved.get("params"), dict)
    effective = (
        extra_arguments(native.pop("extra_args", ""))
        if has_form
        else {k: v for k, v in parameters.items() if k in defaults}
    )
    form = dict(saved)
    train = parameters.get("3LC/train_url") or form.get("train_table_url")
    val = parameters.get("3LC/val_url") or form.get("val_table_url", "")
    task = form.get("task_type") or next((k for k, v in TASKS.items() if v == parameters.get("task")), "")
    if not train or not task or (parameters.get("mode") or form.get("mode")) != "train":
        msg = "The source must identify a training run, its task and its input tables"
        raise ValueError(msg)
    form.update(
        train_table_url=train,
        val_table_url=val,
        project_name=parameters.get("3LC/project_name") or form.get("project_name", ""),
        run_name=run_name,
        use_latest=False,
        task_type=task,
        mode="train",
    )
    if not native.get("label_column_name"):
        native.pop("label_column_name", None)
    if native.get("pretrained_model_url"):
        msg = "A custom source checkpoint needs an explicit compatible replacement"
        raise ValueError(msg)
    checkpoint = PurePosixPath(str(native.get("model") or parameters.get("model") or "")).name
    parts = re.fullmatch(r"(yolov8|yolo11)([nsmlx])(-seg|-pose|-cls|-obb)?\.pt", checkpoint)
    if not parts:
        msg = "The source has no recognizable YOLO checkpoint"
        raise ValueError(msg)
    edits = dict(changes)
    size = edits.pop("model_size", CHECKPOINT_SIZES[parts[2]])
    sizes = {label: key for key, label in CHECKPOINT_SIZES.items()}
    if size not in sizes or _INVOCATION.intersection(edits) or "extra_args" in edits:
        msg = "Unsupported training setting change"
        raise ValueError(msg)
    native.update(model=parts[1] + sizes[size] + (parts[3] or "") + ".pt", device="")
    for field in model_fields():
        k = field["id"]
        if k not in native and field.get("group") == "3LC Settings" and parameters.get("3LC/" + k) is not None:
            value = parameters["3LC/" + k]
            if field["type"] == "select":
                value = str(value)
            native[k] = value
    collection_keys = {f["id"] for f in model_fields() if f.get("group") == "3LC Settings"}
    extras = {}
    for k, v in {**effective, **edits}.items():
        if k in _INVOCATION:
            continue
        if k in Parameters.model_fields and (k not in collection_keys or k in edits):
            # Only form fields the trainer supports should be materialized. The source form
            # wins for collection-specific controls that share a name with an Ultralytics option.
            if v is not None:
                native[k] = v
        elif k not in defaults:
            msg = f"Unknown training setting: {k}"
            raise ValueError(msg)
        elif v != defaults[k]:
            if (
                type(v) not in (int, bool, float, str)
                or (isinstance(v, float) and not math.isfinite(v))
                or (isinstance(v, str) and not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,50}", v))
            ):
                msg = f"The saved value for {k} cannot be replayed"
                raise ValueError(msg)
            extras[k] = v
    if extras:
        native["extra_args"] = " ".join(f"{k}={v}" for k, v in extras.items())
    return Configuration.model_validate({**form, "params": native}).model_dump(exclude_unset=True)
