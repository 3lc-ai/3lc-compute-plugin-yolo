# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""Train or collect with Ultralytics YOLO through 3LC's integration, as a job's plan says."""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import tlc
from tlc_plugin_sdk.shared.url_utils import name_of, normalize_url
from tlc_ultralytics import YOLO
from tlc_ultralytics.settings import Settings

from tlc_plugin_yolo.artifacts import cached_model, new_output_dir, record_output_dir
from tlc_plugin_yolo.fields import MODEL_NAME, model_fields
from tlc_plugin_yolo.models import register_model
from tlc_plugin_yolo.request import TASKS, ULTRALYTICS_TASKS

if TYPE_CHECKING:
    from tlc_plugin_yolo.plan import Plan

logger = logging.getLogger(__name__)


@dataclass
class Outcome:
    """What a training or a collection made: its run, once the integration made one, and the final metrics."""

    run: Any = None
    metrics: dict[str, float] = field(default_factory=dict)


def _settings(plan: Plan, root_url: str, run_name: str) -> dict[str, Any]:
    """The integration's 3LC settings for both modes: where the run goes, and what it collects."""
    request = plan.request
    settings: dict[str, Any] = {
        "image_embeddings_dim": request.image_embeddings_dim,
        "image_embeddings_reducer": request.image_embeddings_reducer,
        "conf_thres": request.conf_thres,
        "max_det": request.max_det,
        "collect_loss": request.collect_loss,
        "sampling_weights": request.sampling_weights,
        "exclude_zero_weight_collection": request.exclude_zero_weight_collection,
        "instance_embeddings_dim": request.instance_embeddings_dim,
        "instance_embeddings_reducer": request.instance_embeddings_reducer,
        "ground_truth_instance_embeddings": request.ground_truth_instance_embeddings,
    }
    # Unset, the integration takes the train table's project, makes a name, and writes under the worker's root.
    for key, value in {"project_name": plan.project, "run_name": run_name, "root_url": root_url}.items():
        if value:
            settings[key] = value
    return settings


def _checkpoint(plan: Plan, on_status: Any) -> str:
    """The checkpoint file YOLO loads: the pretrained one, resolved when it is on this machine, or the named one."""
    pretrained = normalize_url(plan.request.pretrained_model_url)
    if not pretrained:
        return cached_model(plan.named)
    on_status(f"Loading pretrained model from: {pretrained}")
    try:
        resolved = str(tlc.Url(pretrained).to_absolute())
    except Exception:
        return pretrained
    if Path(resolved).exists():
        on_status(f"Resolved model path: {resolved}")
        return resolved
    on_status(f"Pretrained path not found locally, using as-is: {pretrained}")
    return pretrained


def _model(plan: Plan, on_status: Any) -> Any:
    """YOLO on the plan's checkpoint, for its task; with none, Ultralytics takes the checkpoint's own."""
    checkpoint = _checkpoint(plan, on_status)
    on_status(f"Loading YOLO model: {checkpoint}")
    return YOLO(checkpoint, task=ULTRALYTICS_TASKS.get(plan.task))


def _keep_weights(plan: Plan, model: Any, run: Any, on_status: Any) -> None:
    """Record the best weights on the run, copied into its folder when the request asks."""
    trainer = getattr(model, "trainer", None)
    best = Path(str(trainer.best)) if trainer is not None and hasattr(trainer, "best") else None
    if best is not None and not best.exists() and hasattr(trainer, "save_dir"):
        best = Path(str(trainer.save_dir)) / "weights" / "best.pt"
    if best is None or not best.exists() or run is None:
        return
    from tlc_plugin_sdk.shared.model_storage import save_model_to_run, store_model_info_in_run

    path = str(best)
    if plan.request.copy_model_to_run:
        try:
            path = save_model_to_run(
                run_url=str(run.url), model_data=None, filename=best.name, source_file=best, on_status=on_status
            )
        except Exception:
            logger.warning("Could not copy %s into the run's folder", best, exc_info=True)
            on_status("The best weights could not be copied into the run's folder; the run names where they are")
    source = normalize_url(plan.request.pretrained_model_url)
    store_model_info_in_run(
        run=run, model_name=plan.named or name_of(source), model_path=path, source_url=source, on_status=on_status
    )


class YOLOModel:
    """The YOLO trainer: ``train`` and ``collect`` run a plan through 3LC's Ultralytics integration."""

    name = MODEL_NAME
    display_name = "YOLO"
    supported_tasks: ClassVar[list[str]] = list(TASKS)

    def get_params(self) -> list[dict[str, Any]]:
        """The fields today's page draws."""
        return model_fields()

    def train(self, plan: Plan, root_url: str, callbacks: dict[str, Any]) -> Outcome:
        """Fine-tune the plan's checkpoint on its tables, collecting 3LC metrics into a new run.

        Without a validation table Ultralytics is handed the train table as one and told not to validate.

        Args:
            plan: What to train.
            root_url: The project root the run goes under; ``""`` for the worker's own.
            callbacks: ``on_run(run)`` as the integration starts, with its run or ``None``; ``on_status(message)``,
                ``on_epoch(epoch, epochs, metrics)`` and ``is_cancelled()``.

        Returns:
            The run and the final metrics; a stopped training returns what it made.

        """
        on_epoch, on_status, is_cancelled = callbacks["on_epoch"], callbacks["on_status"], callbacks["is_cancelled"]
        request = plan.request
        epochs = request.epochs
        extra = dict(request.extra_args)
        if extra:
            on_status(f"Extra YOLO args: {extra}")
        if request.run:
            run_name = request.run
        else:
            from tlc_plugin_sdk.shared.naming import generate_name

            run_name = generate_name()
        on_status(f"Run name: {run_name}")
        settings_kwargs = {
            **_settings(plan, root_url, run_name),
            "exclude_zero_weight_training": request.exclude_zero_weight_training,
            "collection_val_only": request.collection_val_only,
            "collection_disable": request.collection_disable,
            "collection_epoch_interval": request.collection_epoch_interval,
        }
        if request.collection_epoch_start is not None:
            settings_kwargs["collection_epoch_start"] = request.collection_epoch_start
        settings = Settings(**settings_kwargs)
        on_status(f"3LC Settings: {settings_kwargs}")
        skip_val = plan.val is None
        if skip_val:
            on_status("No validation table — training without validation (val=False).")

        output_dir = new_output_dir()
        output_overrides = {"project", "name", "save_dir"}.intersection(extra)
        planned_output = Path(
            str(
                extra.get(
                    "save_dir",
                    Path(str(extra.get("project", output_dir.parent))) / str(extra.get("name", output_dir.name)),
                )
            )
        )
        on_status(f"Planned Ultralytics output folder on this worker: {planned_output.resolve()}")
        model = _model(plan, on_status)

        state: dict[str, Any] = {"epoch": 0, "stop_logged": False, "run": None}

        def on_train_start(trainer: Any) -> None:
            if hasattr(trainer, "_run"):
                state["run"] = trainer._run
                callbacks["on_run"](trainer._run)
                record_output_dir(trainer._run, Path(trainer.save_dir), on_status)

        def on_train_epoch_end(trainer: Any) -> None:
            if is_cancelled():
                trainer.stop = True
                return
            state["epoch"] += 1

        def on_train_batch_end(trainer: Any) -> None:
            if is_cancelled():
                trainer.stop = True
                if not state["stop_logged"]:
                    state["stop_logged"] = True
                    on_status("Stop requested — aborting after current batch...")
                return
            batch_i = getattr(trainer, "batch_i", 0)
            nb = getattr(trainer, "nb", 0)
            batch_frac = (batch_i + 1) / nb if nb > 0 else 0
            metrics = {"phase": "train", "batch": batch_i + 1, "total_batches": nb, "batch_frac": batch_frac}
            on_epoch(state["epoch"] + 1, epochs, metrics)

        def on_fit_epoch_end(trainer: Any) -> None:
            if is_cancelled():
                trainer.stop = True
                # Ultralytics' final evaluation follows the loop with no callback between: collect nothing in it.
                if hasattr(trainer, "_settings"):
                    trainer._settings.collection_disable = True
                    trainer._settings.image_embeddings_dim = 0
                    trainer._settings.instance_embeddings_dim = 0
                return
            metrics: dict[str, float] = {}
            if not skip_val and getattr(trainer, "metrics", None):
                for key, value in trainer.metrics.items():
                    with contextlib.suppress(TypeError, ValueError):
                        metrics[key] = float(value)
            # Without validation the losses are all there is to report.
            if skip_val and getattr(trainer, "loss_items", None) is not None:
                loss_names = ["box_loss", "cls_loss", "dfl_loss", "seg_loss"]
                with contextlib.suppress(Exception):
                    items = trainer.loss_items
                    values = items.cpu().tolist() if hasattr(items, "cpu") else list(items)
                    for i, value in enumerate(values):
                        name = loss_names[i] if i < len(loss_names) else f"loss_{i}"
                        metrics[f"train/{name}"] = float(value)
            on_epoch(state["epoch"], epochs, metrics)

        model.add_callback("on_train_start", on_train_start)
        model.add_callback("on_train_epoch_end", on_train_epoch_end)
        model.add_callback("on_train_batch_end", on_train_batch_end)
        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

        train_kwargs: dict[str, Any] = {
            "tables": {"train": plan.train, "val": plan.train if skip_val else plan.val},
            "epochs": epochs,
            "batch": request.batch,
            "imgsz": request.imgsz,
            "lr0": request.lr0,
            "lrf": request.lrf,
            "optimizer": request.optimizer,
            "patience": request.patience,
            "workers": request.workers,
            "device": request.device or None,
            "settings": settings,
            "project": str(output_dir.parent),
            "name": output_dir.name,
            **extra,
        }
        if not output_overrides:
            train_kwargs.setdefault("exist_ok", True)
        if skip_val:
            train_kwargs["val"] = False
        try:
            on_status("Starting YOLO training...")
            results = model.train(**train_kwargs)
            run = state["run"] or getattr(model, "tlc_run", None)
            metrics: dict[str, float] = {}
            for key, value in getattr(results, "results_dict", {}).items():
                with contextlib.suppress(TypeError, ValueError):
                    metrics[key] = float(value)
            _keep_weights(plan, model, run, on_status)
            return Outcome(run, metrics)
        except (Exception, KeyboardInterrupt):
            if is_cancelled():
                on_status(f"Training stopped after epoch {state['epoch']}/{epochs}")
                return Outcome(state["run"])
            raise
        finally:
            trainer = getattr(model, "trainer", None)
            actual_output = getattr(trainer, "save_dir", None)
            if actual_output is not None:
                record_output_dir(state["run"] or getattr(trainer, "_run", None), Path(actual_output), on_status)

    def collect(self, plan: Plan, root_url: str, callbacks: dict[str, Any]) -> Outcome:
        """Run the plan's checkpoint once over its tables, collecting 3LC metrics into a new run.

        Args:
            plan: What to collect with.
            root_url: The project root the run goes under; ``""`` for the worker's own.
            callbacks: As :meth:`train` takes them.

        Returns:
            The run; a stopped collection returns what it made.

        """
        on_epoch, on_status, is_cancelled = callbacks["on_epoch"], callbacks["on_status"], callbacks["is_cancelled"]
        request = plan.request
        settings_kwargs = _settings(plan, root_url, request.run)
        settings = Settings(**settings_kwargs)
        on_status(f"3LC Settings: {settings_kwargs}")

        # The integration collects into the active run when there is one: start from none.
        with contextlib.suppress(Exception):
            if tlc.active_run() is not None:
                tlc.close()

        tables = {"train": plan.train}
        if plan.val is None:
            on_status("No validation table — collecting on train set only.")
        else:
            tables["val"] = plan.val
        output_dir = new_output_dir()
        on_status(f"Ultralytics outputs on this worker: {output_dir}")
        model = _model(plan, on_status)

        def reduction_progress(phase: str, current: int, total: int) -> None:
            if phase == "fit":
                if current == 0 and total > 0:
                    on_status(f"Fitting instance embedding reducer on {total} vectors...")
                elif current == total and total > 0:
                    on_status("Reducer fitted.")
            elif phase == "transform":
                if total > 0:
                    on_status(f"Transforming embeddings {current}/{total}...")
                    on_epoch(
                        0,
                        1,
                        {"phase": "collect", "batch": current, "total_batches": total, "batch_frac": current / total},
                    )
            elif phase == "image_embeddings":
                on_status("Reducing image embeddings (server-side)...")
            elif phase == "image_embeddings_done":
                on_status("Image embeddings reduced.")

        state: dict[str, int] = {"nb": 0}

        def on_val_start(validator: Any) -> None:
            callbacks["on_run"](getattr(validator, "_run", None))
            split = getattr(validator, "_current_split", None) or ""
            dataloader = getattr(validator, "dataloader", None)
            state["nb"] = len(dataloader) if dataloader is not None else 0
            on_status(f"Collecting {split} split ({state['nb']} batches)...")

        def on_val_batch_end(validator: Any) -> None:
            if is_cancelled():
                msg = "Collection cancelled by user"
                raise KeyboardInterrupt(msg)
            batch_i = getattr(validator, "batch_i", None)
            if batch_i is None:
                return
            nb = state["nb"]
            batch_frac = (batch_i + 1) / nb if nb > 0 else 0
            on_epoch(0, 1, {"phase": "collect", "batch": batch_i + 1, "total_batches": nb, "batch_frac": batch_frac})

        model.add_callback("on_val_start", on_val_start)
        model.add_callback("on_val_batch_end", on_val_batch_end)

        try:
            on_status("Collecting metrics...")
            model.collect(
                tables=tables,
                settings=settings,
                batch=request.batch,
                imgsz=request.imgsz,
                device=request.device or None,
                progress_callback=reduction_progress,
                project=str(output_dir.parent),
                name=output_dir.name,
                exist_ok=True,
            )
        except (KeyboardInterrupt, Exception):
            if not is_cancelled():
                raise
            on_status("Collection stopped by user")
        finally:
            # Some integration versions keep the collection on tlc.active_run() only.
            run = getattr(model, "tlc_run", None)
            if run is None:
                with contextlib.suppress(Exception):
                    run = tlc.active_run()
            if run is not None:
                record_output_dir(run, output_dir, on_status)
        return Outcome(run)


register_model(YOLOModel())
