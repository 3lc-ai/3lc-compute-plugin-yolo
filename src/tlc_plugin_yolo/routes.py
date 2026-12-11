# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""YOLO's saved presets, as relative Litestar route handlers.

Returned by ``YoloPlugin.get_route_handlers()`` and served by the plugin's own app under ``/api/plugins/yolo/``: the
preset bar's list, save and delete. Jobs, their check and their list are the host's. Handlers are ``def`` (Litestar
runs them in a threadpool) because the store blocks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from litestar import get, post
from litestar.exceptions import ValidationException
from litestar.params import FromPath

from tlc_plugin_yolo.project_store import ProjectStore, TrainingProject

if TYPE_CHECKING:
    from litestar.handlers import BaseRouteHandler


def get_route_handlers() -> list[BaseRouteHandler]:
    """Build YOLO's preset routes (fresh per call, for per-app registration)."""

    @get("/projects", sync_to_thread=True)
    def list_projects() -> list[dict[str, Any]]:
        """The saved presets, newest first, each with the form's values as the request's fields."""
        return [project.listed() for project in ProjectStore().list_projects()]

    @post("/projects", status_code=200, sync_to_thread=True)
    def save_project(data: dict[str, Any]) -> dict[str, Any]:
        try:
            project = ProjectStore().save_project(TrainingProject.from_dict({"name": "Untitled", **data}))
        except ValueError as refused:
            raise ValidationException(str(refused)) from None
        return {"id": project.id, "created": project.created}

    @post("/projects/{project_id:str}/delete", status_code=200, sync_to_thread=True)
    def delete_project(project_id: FromPath[str]) -> dict[str, Any]:
        if ProjectStore().delete_project(project_id):
            return {"deleted": True}
        return {"error": "Not found"}

    return [list_projects, save_project, delete_project]
