# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""YOLO plugin: train an Ultralytics YOLO model on 3LC tables, or collect 3LC metrics with one."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tlc_plugin_sdk import ComputePlugin

from tlc_plugin_yolo import routes as _routes
from tlc_plugin_yolo.plan import plan_training
from tlc_plugin_yolo.request import PCA_MAX_DIM, YoloRequest

if TYPE_CHECKING:
    from tlc_plugin_sdk.job_context import JobContext


def _stamp_last_run(config_id: str) -> None:
    """Record that the preset ``config_id`` was used for a finished run (best-effort, as the list shows it).

    A worker on another machine has its own store, where the preset is not: the stamp then lands nowhere, and the
    run is not failed for it.
    """
    if not config_id:
        return
    from tlc_plugin_yolo.runtime import get_store

    store = get_store()
    if store is not None:
        with contextlib.suppress(Exception):
            store.update_last_run(config_id)


class YoloPlugin(ComputePlugin):
    """Train an Ultralytics YOLO model on 3LC tables, or collect 3LC metrics with one, into a new 3LC run."""

    request_model = YoloRequest

    _ui_cache: str | None = None

    def initialise_runtime(self) -> None:
        """Load the trainer and open the saved presets."""
        from tlc_plugin_yolo.runtime import initialise

        initialise()

    def get_ui_fragment(self) -> str:
        """The page, with the shared data-source and preset scripts, and the bounds its own controls take."""
        if self._ui_cache is None:
            from tlc_plugin_sdk.shared.data_source_ui import data_source_ui_script
            from tlc_plugin_sdk.shared.preset_ui import preset_ui_script
            from tlc_plugin_sdk.shared.ui_inject import inject_scripts

            raw = (Path(__file__).resolve().parent / "ui.html").read_text(encoding="utf-8")
            fields = YoloRequest.model_json_schema()["properties"]
            workers = fields["workers"]
            for marker, value in {
                "__WORKER_DEFAULT__": workers["default"],
                "__WORKER_MIN__": workers["minimum"],
                "__WORKER_MAX__": workers["maximum"],
                "__PCA_MAX_DIM__": PCA_MAX_DIM,
                "__COPY_CHECKED__": "checked" if fields["copy_model_to_run"]["default"] else "",
            }.items():
                raw = raw.replace(marker, str(value))
            self._ui_cache = inject_scripts(raw, data_source_ui_script(), preset_ui_script())
        return self._ui_cache

    def check(self, request: YoloRequest) -> dict[str, Any]:
        """What the job would run, or why it can't: the task, the checkpoint, the tables' rows and the project."""
        return plan_training(request).facts()

    def run_job(self, ctx: JobContext) -> None:
        """Train or collect as the plan says, reporting the run as ``run`` and the job's result once it exists.

        The run goes into the project the host names for the job (``project_name``), else the request's, else the
        train table's. A run that ended stamps the preset it came from (``config_id``).
        """
        request: YoloRequest = ctx.request
        plan = plan_training(request, host_project=str(ctx.params.get("project_name") or "").strip())
        plan.make(ctx)
        if not ctx.cancelled:
            _stamp_last_run(request.config_id)

    def get_route_handlers(self) -> list[Any]:
        """Serve YOLO's routes for today's page, and the SDK's ``/browse`` for its pretrained-checkpoint picker."""
        from tlc_plugin_sdk.shared.data_source_routes import data_source_route_handlers

        return [*_routes.get_route_handlers(), *data_source_route_handlers()]
