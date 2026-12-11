# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""Detect the ML task type from a 3LC table's schema for YOLO training."""

from __future__ import annotations

from typing import Any


def detect_task(table_url: str) -> dict[str, Any]:
    """Read a table's schema and detect the task type.

    The task is the one the plan reads from the labels (:func:`~tlc_plugin_yolo.plan.labels_task`), ``unknown``
    when they show none YOLO trains.

    Args:
        table_url: URL of the 3LC table to inspect.

    Returns:
        Dict with task, details, and the table's project (``project_name``, ``project_url``,
        ``project_root_url``); also ``error`` when the table cannot be read, so the UI can keep Start
        disabled and say why.

    """
    try:
        import tlc
        from tlc_plugin_sdk.shared.table_context import table_project_context

        from tlc_plugin_yolo.plan import labels_task

        table = tlc.Table.from_url(table_url)
        task = labels_task(table) or "unknown"
        project = table_project_context(table)
    except Exception as e:
        error = f"Could not load table: {e}"
        return {
            "task": "unknown",
            "details": (
                f"{error}. Task detection must read the table definition at this URL. "
                "Redirecting image files with an alias does not relocate the table metadata "
                "or provide access to it. Check that the selected run target can read this URL "
                "and that its storage provider is initialized."
            ),
            "error": error,
            "project_name": "",
        }

    return {
        "task": task,
        "details": f"Detected task: {task}",
        **project,
    }
