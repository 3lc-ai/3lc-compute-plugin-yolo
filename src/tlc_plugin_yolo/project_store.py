# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""Persist training projects as JSON files, and read a saved or posted form as the request's fields."""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tlc_plugin_yolo.request import CHECKPOINTS, YoloRequest

#: What a form names that the request doesn't: the page's one model, the detected task, the preset's name and times.
NOT_FIELDS = frozenset({"model_name", "task_type", "name", "created", "last_run"})
#: The form's names of the request's fields.
RENAMED = {"run_name": "run", "project_name": "project", "id": "config_id"}


def form_values(form: Mapping[str, Any]) -> dict[str, Any]:
    """A form of today's page or of YOLO 0.2.7's, saved or posted, as the request's fields; never validated.

    The parameters come out of ``params``; the checkpoint becomes its family and size, and its task when the form's
    was unknown, and no checkpoint (``""``) the defaults; an empty value of a field that isn't text is left out, for
    the field's default. Keys of the host's (``_alias_overrides``) are dropped; anything else passes through for the
    model to refuse.
    """
    params = form.get("params")
    values: dict[str, Any] = {}
    for key, value in {**form, **(params if isinstance(params, Mapping) else {})}.items():
        if key in NOT_FIELDS or key.startswith("_") or (key == "params" and isinstance(value, Mapping)):
            continue
        name = RENAMED.get(key, key)
        model_field = YoloRequest.model_fields.get(name)
        if value == "" and model_field is not None and not isinstance(model_field.default, str):
            continue
        values[name] = value
    model = values.get("model")
    if isinstance(model, str) and (not model or model in CHECKPOINTS):
        del values["model"]
        if model:
            values["model_family"], values["model_size"], task = CHECKPOINTS[model]
            if form.get("task_type") == "unknown":
                values["task"] = task
    return values


@dataclass
class TrainingProject:
    """A saved training configuration."""

    id: str = ""
    name: str = ""
    run_name: str = ""  # 3LC Run name (empty = random)
    project_name: str = ""  # 3LC project for Run association
    model_name: str = ""  # "yolov8", etc.
    task_type: str = ""  # "classification", "detection", ...
    train_table_url: str = ""
    val_table_url: str = ""
    use_latest: bool = False  # Resolve .latest() at train time
    mode: str = "train"  # "train" or "collect"
    params: dict[str, Any] = field(default_factory=dict)
    created: str = ""
    last_run: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrainingProject:
        """A project from its JSON: keys it doesn't have are ignored, and missing ones take their defaults."""
        return cls(**{key: value for key, value in data.items() if key in cls.__dataclass_fields__})


class ProjectStore:
    """Persist training projects as JSON files on disk."""

    def __init__(self, store_dir: str | None = None) -> None:
        if store_dir:
            self._dir = Path(store_dir)
        else:
            self._dir = Path.home() / ".3lc-training" / "projects"
        self._dir.mkdir(parents=True, exist_ok=True)

    def _path(self, project_id: str) -> Path:
        return self._dir / f"{project_id}.json"

    def list_projects(self) -> list[TrainingProject]:
        """Return all saved projects, newest first."""
        projects: list[TrainingProject] = []
        for f in sorted(self._dir.glob("*.json")):
            try:
                with open(f) as fh:
                    data = json.load(fh)
                projects.append(TrainingProject.from_dict(data))
            except (json.JSONDecodeError, OSError, TypeError):
                pass
        projects.sort(key=lambda p: p.created or "", reverse=True)
        return projects

    def get_project(self, project_id: str) -> TrainingProject | None:
        """Load a project by id."""
        path = self._path(project_id)
        if not path.exists():
            return None
        try:
            with open(path) as f:
                data = json.load(f)
            return TrainingProject.from_dict(data)
        except (json.JSONDecodeError, OSError, TypeError):
            return None

    def save_project(self, project: TrainingProject) -> TrainingProject:
        """Save a project (creates new id if empty).

        A save of a stored id that leaves ``created`` empty or ``last_run`` unset keeps the stored
        values: a page that does not send them back must not make an old preset look new or unused.
        """
        if project.id:
            stored = self.get_project(project.id)
            if stored is not None:
                project.created = project.created or stored.created
                if project.last_run is None:
                    project.last_run = stored.last_run
        if not project.id:
            project.id = str(uuid.uuid4())
        if not project.created:
            project.created = datetime.now(UTC).isoformat()
        with open(self._path(project.id), "w") as f:
            json.dump(asdict(project), f, indent=2)
        return project

    def delete_project(self, project_id: str) -> bool:
        """Delete a project. Returns True if it existed."""
        path = self._path(project_id)
        if path.exists():
            path.unlink()
            return True
        return False

    def update_last_run(self, project_id: str) -> None:
        """Update last_run timestamp on a project."""
        project = self.get_project(project_id)
        if project:
            project.last_run = datetime.now(UTC).isoformat()
            self.save_project(project)
