# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""Prepare the native YOLO job for either a Hub form or an MCP request."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, create_model, model_validator

from tlc_plugin_yolo.fields import MODEL_NAME, PCA_MAX_DIM, TASKS, model_fields
from tlc_plugin_yolo.models.base import unsupported_param_ids

Text = Annotated[str, Field(max_length=4096)]
Identifier = Annotated[str, Field(max_length=160, pattern=r"^[A-Za-z0-9_-]*$")]


class ClosedModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


def _parameter_types() -> dict[str, Any]:
    """Translate the trainer's field descriptors once, including browser numeric input."""
    result = {}
    for field in model_fields():
        kind = field["type"]
        default = field["default"]
        metadata = {"title": field["label"], "description": field.get("help", "")}
        if field["id"] == "instance_embeddings_dim":
            # PCA uses the same control as a number field. Other reducers use its select options.
            value_type = int
            default = int(default)
            metadata.update(ge=0, le=PCA_MAX_DIM)
        elif kind == "number":
            base_type = int if field["step"] >= 1 else float
            number = Annotated[base_type, Field(ge=field["min"], le=field["max"])]
            value_type = number | Literal[""] if default == "" else number
        elif kind == "select":
            value_type = Literal[tuple(option["value"] for option in field["options"])]
        elif kind == "checkbox":
            value_type = bool
        else:
            value_type = Text
        result[field["id"]] = (value_type, Field(default=default, **metadata))
    return result


class FileSettings(ClosedModel):
    pretrained_model_url: Text = ""
    copy_model_to_run: bool = True
    workers: int = Field(default=8, ge=0, le=32)


Parameters = create_model("Parameters", __base__=FileSettings, **_parameter_types())


class Configuration(ClosedModel):
    """The editable YOLO form. The preset identity is display metadata only."""

    train_table_url: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4096)]
    val_table_url: Text = ""
    project_name: Text = ""
    run_name: Text = ""
    model_name: Literal[MODEL_NAME] = MODEL_NAME
    task_type: Literal[("", "unknown", *TASKS)] = ""
    mode: Literal["train", "collect"] = "train"
    use_latest: bool = False
    params: Parameters = Field(default_factory=Parameters)
    id: Identifier = ""
    name: Text = ""

    @model_validator(mode="after")
    def check_dimensions(self) -> Configuration:
        p = self.params
        if p.instance_embeddings_reducer != "pca" and p.instance_embeddings_dim not in (0, 2, 3):
            msg = "Instance embedding dimensions other than 0, 2 or 3 require PCA"
            raise ValueError(msg)
        return self


def extra_arguments(raw: str) -> dict[str, Any]:
    """Parse the trainer's key=value overrides in order, including the effective image size."""
    result = {}
    for token in raw.split():
        key, separator, value = token.partition("=")
        if not separator or not key:
            continue
        if value.lower() in {"true", "false"}:
            result[key] = value.lower() == "true"
            continue
        try:
            result[key] = int(value)
        except ValueError:
            try:
                result[key] = float(value)
            except ValueError:
                result[key] = value
    return result


def prepare(config: Configuration) -> dict[str, Any]:
    """Freeze the form once. The host owns placement, data copying and dispatch."""
    form = config.model_dump()
    params = form["params"]
    fields = model_fields()
    if config.task_type in TASKS:
        checkpoints = next(field["options"] for field in fields if field["id"] == "model")
        compatible = [option["value"] for option in checkpoints if option["task"] == config.task_type]
        if "model" not in config.params.model_fields_set:
            params["model"] = compatible[0]
        elif not params["pretrained_model_url"] and params["model"] not in compatible:
            msg = f"Choose a {config.task_type} checkpoint for this table"
            raise ValueError(msg)
    for key in unsupported_param_ids(fields, config.task_type):
        params.pop(key, None)
    if params.get("instance_embeddings_dim") == 0:
        params["ground_truth_instance_embeddings"] = False
    size = params["imgsz"]
    if config.mode == "train":
        size = extra_arguments(params["extra_args"]).get("imgsz", size)
    return {
        "project_config": form,
        "project_id": config.id,
        "project_name": config.project_name,
        "image_resize_max_edge": size if not config.use_latest and type(size) is int and 32 <= size <= 8192 else None,
    }
