# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""The request a YOLO job runs with: its defaults and rules, its title, its checkpoints, and the tool made from it."""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import tomllib
from pathlib import Path
from typing import Any, get_args

import pytest
from conftest import PLUGIN_DIR, TRAIN, TRAIN_ONLY
from tlc_plugin_sdk.mcp import request_tool, stale_tools
from tlc_plugin_sdk.request import RequestProblems, validate_request

from tlc_plugin_yolo.request import (
    CHECKPOINTS,
    TASK_SUFFIXES,
    TASKS,
    ULTRALYTICS_TASKS,
    YoloRequest,
    checkpoint_name,
)

# The asset names of the three families in Ultralytics 8.4.165's ultralytics/utils/downloads.py, the version uv.lock
# pins, as its GITHUB_ASSETS_NAMES builds them.
PINNED_ULTRALYTICS = "8.4.165"
PINNED_ASSETS = frozenset(
    [f"yolov8{k}{suffix}.pt" for k in "nsmlx" for suffix in ("", "-cls", "-seg", "-pose", "-obb", "-oiv7")]
    + [f"yolo11{k}{suffix}.pt" for k in "nsmlx" for suffix in ("", "-cls", "-seg", "-pose", "-obb")]
    + [f"yolov5{k}{resolution}u.pt" for k in "nsmlx" for resolution in ("", "6")]
)


def _request(**values: Any) -> YoloRequest:
    return YoloRequest(train_table_url=TRAIN, **values)


def _refusal(**values: Any) -> str:
    with pytest.raises(RequestProblems) as refused:
        validate_request(YoloRequest, {"train_table_url": TRAIN, **values})
    return str(refused.value)


def test_a_train_table_is_all_a_request_needs() -> None:
    request = _request()
    assert (request.mode, request.task, request.model_family, request.model_size) == ("train", "", "yolov8", "nano")
    assert (request.epochs, request.batch, request.imgsz, request.workers) == (50, 16, 640, 8)
    assert (request.image_embeddings_dim, request.instance_embeddings_dim) == (2, 2)
    assert request.ground_truth_instance_embeddings is True
    assert request.extra_args == {}
    assert request.collection_epoch_start is None
    assert _refusal(train_table_url="") == "train_table_url: String should have at least 1 character"


def test_what_the_host_or_the_launch_context_adds_is_not_a_field() -> None:
    body = {
        "train_table_url": TRAIN,
        "project_name": "Pets",
        "run_name": "first",
        "title": "x",
        "project_root_url": "s3://bucket/root",
        "_alias_overrides": {"enabled": True},
    }
    assert validate_request(YoloRequest, body) == _request()
    assert _refusal(project_config={}) == "project_config: Extra inputs are not permitted"


def test_collect_drops_the_fields_only_training_uses() -> None:
    train_only = {"epochs": 3, "workers": 0, "extra_args": "imgsz=1024", "collection_disable": True}
    request = validate_request(YoloRequest, {"train_table_url": TRAIN, "mode": "collect", **train_only})
    assert (request.epochs, request.workers, request.extra_args, request.collection_disable) == (50, 8, {}, False)
    # Training keeps them, and refuses the size in Extra Arguments.
    assert _refusal(**train_only) == "extra_args: Set Image Size in its own field"


def test_the_tool_says_which_fields_only_training_uses() -> None:
    assert set(TRAIN_ONLY) == {
        "copy_model_to_run",
        "workers",
        "epochs",
        "lr0",
        "lrf",
        "optimizer",
        "patience",
        "extra_args",
        "exclude_zero_weight_training",
        "collection_disable",
        "collection_val_only",
        "collection_epoch_start",
        "collection_epoch_interval",
    }
    for name, prop in request_tool(YoloRequest).inputSchema["properties"].items():
        assert prop["description"].endswith(" Only when mode is train.") == (name in TRAIN_ONLY), name


def test_extra_arguments_are_taken_as_the_page_types_them() -> None:
    typed = "cos_lr=True weight_decay=0.0005 warmup_epochs=5 cache=ram seed= nan=nan alone"
    assert _request(extra_args=typed).extra_args == {
        "cos_lr": True,
        "weight_decay": 0.0005,
        "warmup_epochs": 5,
        "cache": "ram",
        "seed": "",
        "nan": "nan",
    }
    assert _request(extra_args={"batch": -1}).extra_args == {"batch": -1}


def test_the_image_size_has_one_field_up_to_compute_s_resize_bound() -> None:
    assert _request(imgsz=8192).imgsz == 8192
    assert _refusal(imgsz=8193) == "imgsz: Input should be less than or equal to 8192"
    assert _refusal(extra_args={"imgsz": 1024}) == "extra_args: Set Image Size in its own field"


def test_image_embeddings_take_the_page_s_text_and_two_or_three_dimensions() -> None:
    assert _request(image_embeddings_dim="3").image_embeddings_dim == 3
    assert _refusal(image_embeddings_dim="4") == "image_embeddings_dim: Input should be 0, 2 or 3"


@pytest.mark.parametrize(("reducer", "dimensions"), [("umap", 5), ("pacmap", 64)])
def test_instance_embeddings_other_than_two_or_three_dimensions_need_pca(reducer: str, dimensions: int) -> None:
    assert _refusal(instance_embeddings_reducer=reducer, instance_embeddings_dim=dimensions) == (
        "instance_embeddings_dim: Give 0, 2 or 3, or choose PCA as the reducer for other dimensions"
    )
    assert _request(instance_embeddings_reducer="pca", instance_embeddings_dim=dimensions).instance_embeddings_dim == (
        dimensions
    )
    assert _refusal(instance_embeddings_reducer="pca", instance_embeddings_dim=513) == (
        "instance_embeddings_dim: Input should be less than or equal to 512"
    )


def test_no_instance_embeddings_means_none_of_the_labelled_instances_either() -> None:
    assert _request(instance_embeddings_dim=0).ground_truth_instance_embeddings is False
    assert _request(
        instance_embeddings_dim=0, ground_truth_instance_embeddings=True
    ).ground_truth_instance_embeddings is (False)


def test_the_title_names_the_run_or_table_the_checkpoint_the_task_and_the_mode() -> None:
    assert _request().title() == "pets/train · yolov8n · Train"
    request = _request(run="first", model_family="yolo11", model_size="small", task="segmentation", mode="collect")
    assert request.title() == "first · yolo11s · segmentation · Collect"
    assert _request(pretrained_model_url="s3://bucket/models/pets-best.pt").title() == "pets/train · pets-best · Train"


def test_the_title_starts_with_the_name_of_the_preset_the_form_came_from(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    from tlc_plugin_yolo.project_store import ProjectStore, TrainingProject

    saved = ProjectStore().save_project(TrainingProject(id="", name="Pets baseline", request={}))
    assert _request(config_id=saved.id).title() == "Pets baseline · pets/train · yolov8n · Train"
    assert _request(config_id="gone").title() == "pets/train · yolov8n · Train"


def test_a_preset_is_named_by_its_id_alone() -> None:
    assert "config_id: This is not the id of a saved preset: leave it empty" in _refusal(config_id="../presets/x")


def test_the_preset_the_form_came_from_is_the_page_s_and_no_argument_of_the_tool() -> None:
    assert _request(config_id="pets-baseline").config_id == "pets-baseline"
    assert "config_id" not in request_tool(YoloRequest).inputSchema["properties"]
    (tool,) = json.loads((PLUGIN_DIR / "mcp-tools.json").read_text(encoding="utf-8"))["tools"]
    assert "config_id" not in tool["inputSchema"]["properties"]


def test_each_family_names_its_checkpoints_its_own_way() -> None:
    assert checkpoint_name("yolov8", "small", "segmentation") == "yolov8s-seg.pt"
    assert checkpoint_name("yolo11", "extra-large", "detection") == "yolo11x.pt"
    assert checkpoint_name("yolov5u", "medium", "detection") == "yolov5mu.pt"
    assert checkpoint_name("yolov5u", "medium", "pose") == ""
    assert len(CHECKPOINTS) == 55
    assert set(TASK_SUFFIXES) == set(ULTRALYTICS_TASKS) == set(TASKS)


def _installed_assets() -> frozenset[str] | None:
    """``GITHUB_ASSETS_NAMES`` of the installed Ultralytics, read from its source: importing it imports torch."""
    spec = importlib.util.find_spec("ultralytics")
    if spec is None or spec.origin is None:
        return None
    source = (Path(spec.origin).parent / "utils" / "downloads.py").read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "GITHUB_ASSETS_NAMES" for t in node.targets):
            names = eval(
                compile(ast.Expression(node.value), "downloads.py", "eval"),
                {"__builtins__": {}, "frozenset": frozenset},
            )
            return frozenset(names)
    return None


@pytest.mark.parametrize("ultralytics", ["pinned", "installed"])
def test_every_checkpoint_is_one_ultralytics_publishes(ultralytics: str) -> None:
    assets = PINNED_ASSETS if ultralytics == "pinned" else _installed_assets()
    if assets is None:
        pytest.skip("Ultralytics is not installed here (the plugin's [yolo] extra)")
    assert set(CHECKPOINTS) - assets == set()


def test_the_pinned_asset_names_are_those_of_the_locked_ultralytics() -> None:
    lock = tomllib.loads((PLUGIN_DIR.parents[1] / "uv.lock").read_text(encoding="utf-8"))
    (locked,) = [package["version"] for package in lock["package"] if package["name"] == "ultralytics"]
    assert locked == PINNED_ULTRALYTICS, "copy GITHUB_ASSETS_NAMES' three families from the locked Ultralytics"


def test_the_tool_file_is_the_request_model_s() -> None:
    assert stale_tools(PLUGIN_DIR) is None


def test_the_tool_describes_each_mode_and_names_its_output() -> None:
    description = re.sub(r"\s+", " ", YoloRequest.__doc__ or "")
    assert all(f"{mode} " in description for mode in get_args(YoloRequest.model_fields["mode"].annotation))
    assert "`run`" in description
    assert set(YoloRequest.outputs) == {"run"}
