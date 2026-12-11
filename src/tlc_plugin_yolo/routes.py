# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""Custom routes for the YOLO plugin, as relative Litestar route handlers.

Returned by ``YoloPlugin.get_route_handlers()`` and served by the plugin's own app
(in-process for host mode, reverse-proxied for venv) under ``/api/plugins/yolo/`` —
no static node on the main app, so nothing shadows the generic ``/run`` route. Job
submission / cancellation / queue state stay host-managed via
``/api/plugins/<id>/run`` + ``/api/plugins/jobs`` and the unified ``run_job``
contract. Handlers are ``def`` (Litestar runs them in a threadpool) because they
touch the ProjectStore and the ``tlc`` SDK, which block.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from litestar import Response, get, post
from litestar.exceptions import ValidationException
from litestar.params import FromPath
from tlc_plugin_sdk.request import RequestProblems, validate_request

from tlc_plugin_yolo.models import MODEL_REGISTRY
from tlc_plugin_yolo.project_store import TrainingProject, form_values
from tlc_plugin_yolo.request import YoloRequest
from tlc_plugin_yolo.runtime import get_store
from tlc_plugin_yolo.task_detection import detect_task

if TYPE_CHECKING:
    from litestar.handlers import BaseRouteHandler


def get_route_handlers() -> list[BaseRouteHandler]:
    """Build YOLO's custom route handlers (fresh per call, for per-app registration)."""

    @post("/configuration", status_code=200, sync_to_thread=True)
    def configure(data: dict[str, Any]) -> dict[str, Any]:
        """The run body for today's page's form: the request, with the project and run name the host reads too.

        Nothing is opened or started: the check and the job plan the run.
        """
        try:
            request = validate_request(YoloRequest, form_values(data))
        except RequestProblems as problems:
            raise ValidationException(detail=str(problems)) from None
        body = request.model_dump(mode="json")
        return {"params": {**body, "project_name": request.project, "run_name": request.run}}

    @get("/models", sync_to_thread=True)
    def list_models() -> list[dict[str, Any]]:
        return [
            {"name": m.name, "display_name": m.display_name, "supported_tasks": m.supported_tasks}
            for m in MODEL_REGISTRY.values()
        ]

    @get("/models/status", sync_to_thread=True)
    def models_status() -> dict[str, Any]:
        """How many models loaded and, when none did, why — in words the UI can show."""
        from tlc_plugin_yolo import models as models_pkg

        error = models_pkg.DISCOVERY_ERROR
        return {"count": len(MODEL_REGISTRY), "error": error, "hint": models_pkg.discovery_hint(error)}

    # get_params() is model-defined (list or dict, heterogeneous by model) → Any body.
    @get("/models/{name:str}/params", sync_to_thread=True)
    def model_params(name: FromPath[str]) -> Response[Any]:
        model = MODEL_REGISTRY.get(name)
        if not model:
            return Response({"error": f"Model '{name}' not found"}, status_code=404)
        return Response(model.get_params())

    @post("/detect-task", status_code=200, sync_to_thread=True)
    def detect_task_route(data: dict[str, Any]) -> dict[str, Any]:
        url = str(data.get("url", "")).strip()
        if not url:
            return {"error": "url is required"}
        return detect_task(url)

    @get("/projects", sync_to_thread=True)
    def list_projects() -> list[dict[str, Any]]:
        store = get_store()
        # A GET listing tolerates an uninitialised store (empty list).
        return [asdict(p) for p in store.list_projects()] if store else []

    @post("/projects", status_code=200, sync_to_thread=True)
    def save_project(data: dict[str, Any]) -> Response[dict[str, Any]]:
        store = get_store()
        if not store:
            return Response({"error": "YOLO not initialized"})
        project = store.save_project(TrainingProject.from_dict({"name": "Untitled", **data}))
        return Response({"id": project.id, "created": project.created})

    @post("/projects/{project_id:str}/delete", status_code=200, sync_to_thread=True)
    def delete_project(project_id: FromPath[str]) -> Response[dict[str, Any]]:
        store = get_store()
        if not store:
            return Response({"error": "YOLO not initialized"})
        if store.delete_project(project_id):
            return Response({"deleted": True})
        return Response({"error": "Not found"})

    return [
        configure,
        models_status,
        list_models,
        model_params,
        detect_task_route,
        list_projects,
        save_project,
        delete_project,
    ]
