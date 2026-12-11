# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""Model registry — auto-discovers training model implementations."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from tlc_plugin_sdk.request import RequestProblems

from tlc_plugin_yolo.fields import MODEL_NAME

if TYPE_CHECKING:
    from tlc_plugin_yolo.models.yolo import YOLOModel

logger = logging.getLogger(__name__)

MODEL_REGISTRY: dict[str, YOLOModel] = {}


def register_model(model: YOLOModel) -> None:
    """Register a model instance."""
    MODEL_REGISTRY[model.name] = model
    logger.info("Registered training model: %s (%s)", model.name, model.display_name)


# Why the registry is empty, when it is — shown to the person instead of a blank dropdown.
DISCOVERY_ERROR: str = ""


def discover_models() -> None:
    """Import model modules to trigger registration."""
    global DISCOVERY_ERROR  # module-level status, read by the /models/status route
    try:
        from tlc_plugin_yolo.models import yolo  # noqa: F401
    except ImportError as exc:
        DISCOVERY_ERROR = f"{type(exc).__name__}: {exc}"
        logger.warning("YOLO model not available: %s", DISCOVERY_ERROR)
    except Exception as exc:
        DISCOVERY_ERROR = f"{type(exc).__name__}: {exc}"
        logger.exception("Failed to load YOLO model")

    if MODEL_REGISTRY:
        DISCOVERY_ERROR = ""
        logger.info("Discovered %d training model(s): %s", len(MODEL_REGISTRY), list(MODEL_REGISTRY.keys()))
    else:
        logger.warning("No training models discovered — model dropdown will be empty")


def ensure_discovered() -> None:
    """Run discovery again if the registry is still empty.

    A failed import is not cached, so a cause that has gone away (a network blip reaching the
    account service, a bucket that became reachable) is not held against the worker for its
    whole life; a cause that is still there fails again and refreshes :data:`DISCOVERY_ERROR`.
    """
    if not MODEL_REGISTRY:
        discover_models()


def discovery_hint(error: str) -> str:
    """What to do about a discovery failure, in words the person can act on — ``""`` if unknown."""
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


def discovery_failure() -> str:
    """Why no trainer loaded on this worker: the discovery failure and what to do about it."""
    if not DISCOVERY_ERROR:
        return "No training models are available on this worker (model discovery registered none)."
    hint = discovery_hint(DISCOVERY_ERROR)
    return f"No training models are available on this worker because model discovery failed: {DISCOVERY_ERROR}" + (
        f" {hint}" if hint else ""
    )


def load_trainer() -> YOLOModel:
    """The YOLO trainer, its library loaded on this worker.

    Raises:
        RequestProblems: When the library does not load here, with the reason and what to do about it.

    """
    ensure_discovered()
    trainer = MODEL_REGISTRY.get(MODEL_NAME)
    if trainer is None:
        raise RequestProblems.one(discovery_failure())
    return trainer
