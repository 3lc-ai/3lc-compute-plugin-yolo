# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""The YOLO trainer, loaded on the worker that runs a job, or why it doesn't load there."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from tlc_plugin_sdk.request import RequestProblems

if TYPE_CHECKING:
    from tlc_plugin_yolo.models.yolo import YOLOModel

logger = logging.getLogger(__name__)


def discovery_hint(error: str) -> str:
    """What to do about a trainer that doesn't load, in words the person can act on — ``""`` if unknown."""
    if not error:
        return ""
    if "libGL" in error or "libgthread" in error or "libglib" in error:
        return (
            "OpenCV needs system libraries this machine lacks: install libgl1 and libglib2.0-0, then reload the plugin."
        )
    if "tlc_ultralytics" in error or "ultralytics" in error:
        return "The [yolo] extra is not installed in this plugin's environment: reinstall the plugin with it."
    if "API key" in error or "AccountService" in error or "rejected key" in error:
        return (
            "The worker's 3LC API key was refused by the account service. On a remote node this usually means "
            "the node's environment names no 3LC backend (TLC_RUNTIME_CONFIG) or carries a key for another one: "
            "check the provider's node environment settings."
        )
    if "root URL is not writable" in error or "PROJECT_ROOT" in error:
        return (
            "The worker cannot write the 3LC project root. On a remote node set a project root URL the node can "
            "write, with the credentials for it, in the provider's node environment settings."
        )
    return ""


def discovery_failure(error: str) -> str:
    """Why the trainer doesn't load on this worker, and what to do about it."""
    hint = discovery_hint(error) or "See the Compute Service's log."
    return f"YOLO can't be loaded on this worker ({error}). {hint}"


def load_trainer() -> YOLOModel:
    """The YOLO trainer, its library loaded on this worker.

    A failed import is not kept: a cause that has gone away (a network blip reaching the account service, a bucket
    that became reachable) is not held against the worker for its whole life, and one still there fails again.

    Raises:
        RequestProblems: When the library does not load here, with the reason and what to do about it.

    """
    try:
        from tlc_plugin_yolo.models.yolo import YOLOModel
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        logger.warning("The YOLO trainer does not load: %s", error, exc_info=not isinstance(exc, ImportError))
        raise RequestProblems.one(discovery_failure(error)) from None
    return YOLOModel()
