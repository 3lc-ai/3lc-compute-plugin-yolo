# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""Saved presets as JSON files, and a preset any YOLO version saved read as the request's fields."""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tlc_plugin_yolo.request import CHECKPOINTS, PRESET_ID, YoloRequest

#: What a saved preset names that the request doesn't: the preset itself, its times, and 0.2.7's one model and the
#: task it detected.
NOT_FIELDS = frozenset({"id", "name", "created", "last_run", "model_name", "task_type"})
#: 0.2.7's names of the request's fields.
RENAMED = {"run_name": "run", "project_name": "project"}


def form_values(stored: Mapping[str, Any]) -> dict[str, Any]:
    """A saved preset as the request's fields, the form's values; never validated.

    A preset saved from this page holds them under ``request``, as the page posts them. One YOLO 0.2.7 saved holds a
    nested form: the parameters come out of ``params``, the checkpoint becomes its family and size, and its task when
    the form's was unknown, and no checkpoint (``""``) the defaults; an empty number is left out, for the field's
    default. Keys of the host's (``_alias_overrides``) are dropped; anything else passes through, a value out of
    bounds included, for the check to refuse once it is in the form.
    """
    request = stored.get("request")
    form = request if isinstance(request, Mapping) else stored
    params = form.get("params")
    values: dict[str, Any] = {}
    for key, value in {**form, **(params if isinstance(params, Mapping) else {})}.items():
        if key in NOT_FIELDS or key.startswith("_") or (key == "params" and isinstance(value, Mapping)):
            continue
        name = RENAMED.get(key, key)
        model_field = YoloRequest.model_fields.get(name)
        if value == "" and model_field is not None and isinstance(model_field.default, int | float | None):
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
    """A saved preset: its name, and the form's values as the request's fields."""

    id: str = ""
    name: str = ""
    request: dict[str, Any] = field(default_factory=dict)
    created: str = ""
    last_run: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrainingProject:
        """A preset from what any YOLO version saved, or from what the preset bar posts (the form's values, flat)."""
        return cls(
            id=str(data.get("id") or ""),
            name=str(data.get("name") or ""),
            request=form_values(data),
            created=str(data.get("created") or ""),
            last_run=data.get("last_run"),
        )

    def listed(self) -> dict[str, Any]:
        """The preset as the preset bar lists it: its id, name and times, and the form's values."""
        return {"id": self.id, "name": self.name, "created": self.created, "last_run": self.last_run, **self.request}


class ProjectStore:
    """Saved presets as JSON files, one per preset, under ``~/.3lc-training/projects``."""

    def __init__(self, store_dir: str | None = None) -> None:
        if store_dir:
            self._dir = Path(store_dir)
        else:
            self._dir = Path.home() / ".3lc-training" / "projects"
        self._dir.mkdir(parents=True, exist_ok=True)

    def _path(self, project_id: str) -> Path | None:
        """The file of the preset ``project_id``; none for an id that would name a file outside the store."""
        return self._dir / f"{project_id}.json" if PRESET_ID.fullmatch(project_id) else None

    def list_projects(self) -> list[TrainingProject]:
        """Return all saved projects, newest first."""
        projects: list[TrainingProject] = []
        for f in sorted(self._dir.glob("*.json")):
            try:
                with open(f) as fh:
                    data = json.load(fh)
                projects.append(TrainingProject.from_dict(data))
            except (json.JSONDecodeError, OSError, AttributeError):
                pass
        projects.sort(key=lambda p: p.created or "", reverse=True)
        return projects

    def get_project(self, project_id: str) -> TrainingProject | None:
        """Load a project by id."""
        path = self._path(project_id)
        if path is None or not path.exists():
            return None
        try:
            with open(path) as f:
                data = json.load(f)
            return TrainingProject.from_dict(data)
        except (json.JSONDecodeError, OSError, AttributeError):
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
        path = self._path(project.id)
        if path is None:
            msg = "A preset's id is letters, digits, '_' and '-'"
            raise ValueError(msg)
        with open(path, "w") as f:
            json.dump(asdict(project), f, indent=2)
        return project

    def delete_project(self, project_id: str) -> bool:
        """Delete a project. Returns True if it existed."""
        path = self._path(project_id)
        if path is not None and path.exists():
            path.unlink()
            return True
        return False

    def update_last_run(self, project_id: str) -> None:
        """Stamp a preset's last run; the rest of its file stays as the version that saved it wrote it."""
        path = self._path(project_id)
        if path is None:
            return
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return
        data["last_run"] = datetime.now(UTC).isoformat()
        path.write_text(json.dumps(data, indent=2))
