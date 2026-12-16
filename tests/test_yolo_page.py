# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: AGPL-3.0-only
"""The page in a browser, on the packaged runtime: its fields are the request model's, it draws what the check found
and hides the fields the mode and the task don't use, and the body it starts is the model's."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest

pytest.importorskip("tlc_plugin_sdk.page_harness")

from conftest import CLASSES, PAGE_BODY, PLUGIN_DIR, TRAIN, TRAIN_ONLY, VAL, Ultralytics
from tlc_plugin_sdk.harness import PluginHarness, request_page_problems
from tlc_plugin_sdk.page_harness import PluginPage, open_page
from tlc_plugin_sdk.request import validate_request

from tlc_plugin_yolo.plan import NO_INSTANCES
from tlc_plugin_yolo.request import INSTANCE_TASKS, TASKS, YoloRequest

START = "Start Ultralytics YOLO"
# The preset bar has its list, and has opened the form on a draft or the defaults.
PRESETS = "() => !document.getElementById('yolo-presets-select').disabled"
# What the page shows: the task select's first option, the lines drawn from the check, and the named fields hidden, by
# the runtime for the mode (data-modes) and by the page for the task (data-tasks).
SHOWN = """() => ({
  task: document.getElementById('yolo-task').options[0].textContent,
  data: document.getElementById('yolo-data-facts').textContent,
  model: document.getElementById('yolo-model-facts').textContent,
  hidden: [...document.querySelectorAll('[data-modes], [data-tasks]')]
    .filter(el => el.hidden || el.style.display === 'none')
    .flatMap(el => [...el.querySelectorAll('[name]')].map(field => field.name)),
  disabled: [...document.querySelectorAll('#yolo-page [name]')].filter(field => field.disabled)
    .map(field => field.name),
  mode: [...document.querySelectorAll('#yolo-mode-buttons [aria-pressed=true]')].map(button => button.textContent),
  help: document.getElementById('yolo-mode-help').textContent,
})"""
# The two lines drawn from the check, each with its height and the room it keeps, and where the start button is.
ROOM = """() => {
  const line = id => [document.getElementById(id).offsetHeight, document.getElementById(id).style.minHeight];
  return {data: line('yolo-data-facts'), model: line('yolo-model-facts'),
    below: document.querySelector('[data-start]').getBoundingClientRect().top + window.scrollY};
}"""
READY = "() => !document.querySelector('[data-start]').disabled"
INSTANCE_FIELDS = ["instance_embeddings_dim", "instance_embeddings_reducer", "ground_truth_instance_embeddings"]


def _drawn(text: str) -> str:
    """Wait for: the model's facts line says ``text``."""
    return f"() => document.getElementById('yolo-model-facts').textContent === {json.dumps(text)}"


def _refused(sentence: str) -> str:
    """Wait for: Start waits for ``sentence``."""
    return f"() => document.querySelector('[data-start]').title === {json.dumps(sentence)}"


@pytest.fixture
def harness(ultralytics: Ultralytics) -> Iterator[PluginHarness]:
    with PluginHarness.from_manifest(PLUGIN_DIR) as harnessed:
        yield harnessed


@pytest.fixture
def page(harness: PluginHarness) -> Iterator[PluginPage]:
    with open_page(harness) as opened:
        opened.frame.wait_for_function(PRESETS)
        yield opened
        assert opened.errors == []


def _shown(page: PluginPage) -> dict[str, Any]:
    shown: dict[str, Any] = page.frame.evaluate(SHOWN)
    return shown


def test_the_page_and_the_tool_are_the_request_model() -> None:
    assert request_page_problems(PLUGIN_DIR) == []


def test_the_page_names_ultralytics_and_lists_its_jobs_under_the_form_and_its_help_under_them() -> None:
    html = (PLUGIN_DIR / "ui.html").read_text(encoding="utf-8")
    assert html.index('class="plugin-license-note"') < html.index('aria-label="Ultralytics"') < html.index("</h1>")
    assert html.index("data-start") < html.index('<tlc-job-list heading="YOLO jobs">')
    assert html.index("</tlc-job-list>") < html.index('<details class="plugin-help">')


def test_the_fields_of_a_mode_and_of_instance_tasks_are_the_models(page: PluginPage) -> None:
    marked = page.frame.evaluate("""() => ({
      modes: [...document.querySelectorAll('[data-modes]')].map(el => el.getAttribute('data-modes')),
      train: [...document.querySelectorAll('[data-modes] [name]')].map(field => field.name),
      tasks: [...new Set([...document.querySelectorAll('[data-tasks]')].map(el => el.getAttribute('data-tasks')))],
      instance: [...document.querySelectorAll('[data-tasks] [name]')].map(field => field.name),
    })""")
    assert set(marked["modes"]) == {"train"}
    assert sorted(marked["train"]) == sorted(TRAIN_ONLY)
    assert marked["tasks"] == [" ".join(task for task in TASKS if task in INSTANCE_TASKS)]
    assert sorted(marked["instance"]) == sorted(INSTANCE_FIELDS)
    assert set(NO_INSTANCES) <= set(INSTANCE_FIELDS)


def test_before_a_train_table_start_says_what_it_needs(page: PluginPage) -> None:
    waits = f"Choose a table to enable {START}."
    assert page.start_button() == (True, waits, waits)
    shown = _shown(page)
    assert (shown["task"], shown["data"], shown["model"]) == ("From the labels", "", "")
    assert (shown["mode"], shown["help"]) == (["Train"], "Train a YOLO model with 3LC metrics collection.")
    assert shown["hidden"] == []
    swap = page.frame.evaluate(
        "() => [document.getElementById('yolo-swap').disabled, document.getElementById('yolo-swap').title]"
    )
    assert swap == [True, "Nothing to swap: both table fields are empty."]
    assert page.checked() == []
    assert page.started() == []


def test_a_detection_table_shows_its_task_rows_and_checkpoint(page: PluginPage) -> None:
    page.set("#yolo-train-table", TRAIN)
    page.set("#yolo-val-table", VAL)
    page.frame.wait_for_function(_drawn("Checkpoint: yolov8n.pt, for detection."))
    shown = _shown(page)
    assert (shown["task"], shown["data"]) == ("From the labels: detection", "10 training rows, 10 validation rows.")
    assert shown["hidden"] == []
    assert page.start_button() == (False, "", "")

    page.frame.select_option("#yolo-family", "yolo11")
    page.frame.select_option("#yolo-size", "small")
    page.frame.wait_for_function(_drawn("Checkpoint: yolo11s.pt, for detection."))
    page.frame.select_option("#yolo-family", "yolov5u")
    page.frame.wait_for_function(_drawn("Checkpoint: yolov5su.pt, for detection."))


def test_a_classification_table_hides_and_disables_the_instance_fields(page: PluginPage) -> None:
    page.set("#yolo-train-table", CLASSES)
    page.frame.wait_for_function(_drawn("Checkpoint: yolov8n-cls.pt, for classification."))
    shown = _shown(page)
    assert (shown["task"], shown["data"]) == ("From the labels: classification", "10 training rows.")
    assert sorted(shown["hidden"]) == sorted(INSTANCE_FIELDS)
    assert set(INSTANCE_FIELDS) <= set(shown["disabled"])

    # YOLOv5u has no classification checkpoint: Start says so, by the field's label, and the lines keep their room.
    room = page.frame.evaluate(ROOM)
    page.frame.select_option("#yolo-family", "yolov5u")
    refused = "Model: YOLOv5u has only detection checkpoints: choose YOLOv8 or YOLO11"
    page.frame.wait_for_function(_refused(refused))
    assert page.start_button() == (True, refused, refused)
    held = page.frame.evaluate(ROOM)
    assert (held["data"][0], held["model"][0], held["below"]) == (room["data"][0], room["model"][0], room["below"])
    assert _shown(page)["model"] == "", "nothing drawn of a refused form"
    assert sorted(_shown(page)["hidden"]) == sorted(INSTANCE_FIELDS), "the task found stays until another is found"

    page.set("#yolo-train-table", TRAIN)
    page.frame.wait_for_function(_drawn("Checkpoint: yolov5nu.pt, for detection."))
    assert _shown(page)["hidden"] == []
    assert page.frame.evaluate(ROOM)["model"][1] == "", "the check answered: the room is the line's own"


@pytest.mark.parametrize(
    ("labels", "refused"),
    [
        (
            {"annotations": {TRAIN: {"bbs": "bounding_boxes", "boxes": "bounding_boxes"}}},
            "Training table: The table has two box columns, bbs and boxes, and YOLO trains on one: "
            "choose a table with one box column",
        ),
        (
            {"nameless": {TRAIN}},
            "Training table: The labels have no class names: choose a table whose label column names its classes",
        ),
    ],
)
def test_labels_yolo_cant_read_are_refused_before_the_start(
    ultralytics: Ultralytics, page: PluginPage, labels: dict[str, Any], refused: str
) -> None:
    for name, value in labels.items():
        setattr(ultralytics, name, value)
    page.set("#yolo-train-table", TRAIN)
    page.frame.wait_for_function(_refused(refused))
    assert page.start_button() == (True, refused, refused)


def test_a_table_whose_labels_show_no_task_takes_the_one_chosen(ultralytics: Ultralytics, page: PluginPage) -> None:
    ultralytics.tables[TRAIN] = ""
    page.set("#yolo-train-table", TRAIN)
    page.frame.wait_for_function(_refused("Task: The labels don't show a task: choose one"))
    page.frame.select_option("#yolo-task", "segmentation")
    page.frame.wait_for_function(_drawn("Checkpoint: yolov8n-seg.pt, for segmentation."))
    assert _shown(page)["task"] == "From the labels"

    ultralytics.tables[TRAIN] = "detection"
    page.set("#yolo-run", "again")
    page.frame.wait_for_function(_refused("Task: The labels show detection: choose From the labels"))


def test_collecting_no_metrics_on_the_defaults_says_what_to_change_before_the_start(page: PluginPage) -> None:
    page.set("#yolo-train-table", TRAIN)
    page.frame.wait_for_function(_drawn("Checkpoint: yolov8n.pt, for detection."))
    page.frame.check("#yolo-collection-disable")
    refused = (
        "Collect no 3LC metrics: Nothing is collected with it on: set Image Embeddings to Disabled and set Instance "
        "Embeddings to 0, or turn it off"
    )
    page.frame.wait_for_function(_refused(refused))
    assert page.start_button() == (True, refused, refused)

    page.frame.select_option("#yolo-image-dim", "0")
    page.set("#yolo-instance-dim", "0")
    page.frame.wait_for_function(READY)


def test_collect_hides_the_fields_only_training_uses_and_leaves_them_out(page: PluginPage) -> None:
    page.set("#yolo-train-table", TRAIN)
    page.frame.wait_for_function(_drawn("Checkpoint: yolov8n.pt, for detection."))
    page.frame.click("#yolo-mode-buttons [data-mode=collect]")
    shown = _shown(page)
    assert (shown["mode"], shown["help"]) == (
        ["Collect"],
        "Collect metrics on an existing Ultralytics YOLO model (no training).",
    )
    assert sorted(shown["hidden"]) == sorted(TRAIN_ONLY)

    # A training field out of its range doesn't hold Collect up: the runtime leaves it out.
    page.frame.click("#yolo-mode-buttons [data-mode=train]")
    page.set("#yolo-epochs", "5000")
    assert page.start_button()[1] == "Epochs: Value must be less than or equal to 1000."
    page.frame.click("#yolo-mode-buttons [data-mode=collect]")
    page.frame.wait_for_function(READY)
    page.frame.click("[data-start]")
    page.frame.wait_for_function(READY)
    (started,) = page.started()
    assert started["mode"] == "collect"
    assert not TRAIN_ONLY & started.keys()
    assert validate_request(YoloRequest, started).epochs == YoloRequest.model_fields["epochs"].default


def test_start_sends_the_form_and_the_model_runs_it(harness: PluginHarness, page: PluginPage) -> None:
    page.set("#yolo-train-table", TRAIN)
    page.set("#yolo-val-table", VAL)
    page.set("#yolo-run", "first")
    page.set("#yolo-project", "Pets")
    page.frame.wait_for_function(_drawn("Checkpoint: yolov8n.pt, for detection."))
    page.frame.click("[data-start]")
    page.frame.wait_for_function(READY)

    (started,) = page.started()
    assert started == {
        **PAGE_BODY,
        "run": "first",
        "project": "Pets",
        "run_name": "first",
        "project_name": "Pets",
        "title": "first · yolov8n · Train",
    }
    request = validate_request(YoloRequest, started)
    assert request == YoloRequest(train_table_url=TRAIN, val_table_url=VAL, run="first", project="Pets")
    events = harness.run_job({**started, "epochs": 1, "project_root_url": "s3://bucket/root"})
    assert events[-1] == {"event": "done", "status": "completed", "job_id": "job-1"}


def test_an_empty_project_starts_the_run_in_the_train_tables_project(harness: PluginHarness) -> None:
    with open_page(harness, context={"projectName": "Other"}) as page:
        page.frame.wait_for_function(PRESETS)
        page.set("#yolo-train-table", TRAIN)
        page.frame.wait_for_function(_drawn("Checkpoint: yolov8n.pt, for detection."))
        page.frame.click("[data-start]")
        page.frame.wait_for_function(READY)
        # Start clicked while the check asks again after another edit: the table's project still goes with it.
        page.set("#yolo-epochs", "4")
        page.frame.click("[data-start]")
        page.frame.wait_for_function(READY)

        settled, edited = page.started()
        assert (settled["project"], settled["project_name"]) == ("", "Pets")
        assert (edited["epochs"], edited["project"], edited["project_name"]) == (4, "", "Pets")
        assert page.errors == []


def test_a_pretrained_checkpoint_is_the_forms_own_field_in_the_picker(page: PluginPage) -> None:
    picker = page.frame.evaluate("""() => {
      const field = document.getElementById('yolo-pretrained');
      return [!!field.closest('.tlc-ds-wrapper'), !!document.getElementById('yolo-pretrained-ds-browse-btn')];
    }""")
    assert picker == [True, True]
    page.set("#yolo-train-table", TRAIN)
    page.set("#yolo-pretrained", "/models/pets/best.pt")
    page.frame.wait_for_function(_drawn("Checkpoint: best.pt, for detection."))
    page.frame.click("[data-start]")
    page.frame.wait_for_function(READY)
    assert page.started()[0]["pretrained_model_url"] == "/models/pets/best.pt"


def test_a_checkpoint_on_labels_that_show_no_task_trains_its_own_and_shows_every_tasks_fields(
    ultralytics: Ultralytics, page: PluginPage
) -> None:
    page.set("#yolo-train-table", CLASSES)
    page.frame.wait_for_function(_drawn("Checkpoint: yolov8n-cls.pt, for classification."))
    assert sorted(_shown(page)["hidden"]) == sorted(INSTANCE_FIELDS)

    ultralytics.tables[CLASSES] = ""
    page.set("#yolo-pretrained", "/models/pets/best.pt")
    page.frame.wait_for_function(_drawn("Checkpoint: best.pt, with its own task."))
    shown = _shown(page)
    assert (shown["task"], shown["hidden"]) == ("From the labels", [])


def test_embedding_the_labelled_instances_waits_for_instance_embeddings(page: PluginPage) -> None:
    page.set("#yolo-train-table", TRAIN)
    page.frame.wait_for_function(_drawn("Checkpoint: yolov8n.pt, for detection."))
    page.set("#yolo-instance-dim", "0")
    assert "ground_truth_instance_embeddings" in _shown(page)["disabled"]
    page.frame.wait_for_function(READY)
    page.frame.click("[data-start]")
    page.frame.wait_for_function(READY)
    assert validate_request(YoloRequest, page.started()[0]).ground_truth_instance_embeddings is False, (
        "the model turns it off as the page shows"
    )

    page.set("#yolo-instance-dim", "3")
    assert "ground_truth_instance_embeddings" not in _shown(page)["disabled"]


def test_swap_trades_the_two_tables(page: PluginPage) -> None:
    page.set("#yolo-train-table", TRAIN)
    page.frame.click("#yolo-swap")
    tables = page.frame.evaluate(
        "() => [document.getElementById('yolo-train-table').value, document.getElementById('yolo-val-table').value]"
    )
    assert tables == ["", TRAIN]
    assert page.start_button()[1] == f"Choose a table to enable {START}."


# Whether Reset shows: "hidden" while the form is as the page started.
RESET = "() => document.querySelector('.plugin-page-reset').style.visibility"
# The preset bar's drafts in this browser: the train table of each.
DRAFTS = """() => Object.keys(localStorage).filter(key => key.startsWith('tlc-preset-draft:'))
  .map(key => JSON.parse(localStorage.getItem(key)).values.train_table_url)"""


def test_a_kept_page_keeps_its_form_and_reset_drops_the_draft(harness: PluginHarness) -> None:
    with open_page(harness, capabilities=["keep"]) as page:
        page.frame.wait_for_function(PRESETS)
        assert page.frame.evaluate(RESET) == "hidden", "a page as it started"
        page.set("#yolo-train-table", TRAIN)
        page.frame.click("#yolo-mode-buttons [data-mode=collect]")
        page.set("#yolo-run", "kept")
        page.hub.wait_for_function("() => window.kept && window.kept.run === 'kept'")
        kept = page.kept()
        assert kept is not None
        assert {key: kept[key] for key in ("train_table_url", "mode", "run", "run_name")} == {
            "train_table_url": TRAIN,
            "mode": "collect",
            "run": "kept",
            "run_name": "kept",
        }
        assert page.frame.evaluate(RESET) == ""
        page.frame.wait_for_function(f"() => ({DRAFTS})().length")
        assert page.frame.evaluate(DRAFTS) == [TRAIN]

        page.frame.click(".plugin-page-reset")
        assert page.frame.evaluate(DRAFTS) == [], "Reset starts the page over, not on its draft"
        assert page.errors == []


def test_a_kept_page_comes_back_as_it_was_left(harness: PluginHarness) -> None:
    kept = {"train_table_url": CLASSES, "mode": "collect", "model_family": "yolo11", "model_size": "medium"}
    context = {"resourceType": "table", "resourceUrls": [TRAIN]}
    with open_page(harness, context=context, capabilities=["keep"], state=kept) as page:
        page.frame.wait_for_function(PRESETS)
        page.frame.wait_for_function(_drawn("Checkpoint: yolo11m-cls.pt, for classification."))
        shown = _shown(page)
        assert shown["mode"] == ["Collect"]
        assert sorted(shown["hidden"]) == sorted({*TRAIN_ONLY, *INSTANCE_FIELDS})
        assert page.frame.evaluate("() => document.getElementById('yolo-presets-select').value") == "__custom__", (
            "the preset bar opened on the form as it came back: the defaults, changed"
        )
        assert page.frame.evaluate(RESET) == ""
        assert page.errors == []


def test_a_page_opened_for_two_tables_trains_on_the_first_and_validates_on_the_second(harness: PluginHarness) -> None:
    context = {"resourceType": "table", "resourceUrls": [TRAIN, VAL]}
    with open_page(harness, context=context) as page:
        page.frame.wait_for_function(_drawn("Checkpoint: yolov8n.pt, for detection."))
        assert _shown(page)["data"] == "10 training rows, 10 validation rows."
        assert page.checked()[-1]["val_table_url"] == VAL
        assert page.errors == []


# A preset YOLO 0.2.7 saved: its numbers as text, a YOLOv5u checkpoint, and alias overrides in its parameters.
OLD_ID = "6f1d8c1e-0d0f-4d55-9a4e-3f2b8b0a7c11"
OLD_PRESET = {
    "id": OLD_ID,
    "name": "Pets, small",
    "run_name": "",
    "project_name": "Pets",
    "model_name": "yolov8",
    "task_type": "detection",
    "train_table_url": TRAIN,
    "val_table_url": VAL,
    "use_latest": False,
    "mode": "train",
    "params": {
        "model": "yolov5su.pt",
        "epochs": "3",
        "batch": "8",
        "imgsz": "320",
        "extra_args": "cos_lr=True",
        "image_embeddings_dim": "3",
        "collection_epoch_start": "",
        "sampling_weights": True,
        "_alias_overrides": {"enabled": True, "overrides": []},
    },
    "created": "2026-10-01T10:00:00+00:00",
    "last_run": None,
}


def test_a_preset_0_2_7_saved_fills_the_form_and_the_run_names_it_while_unchanged(
    ultralytics: Ultralytics, harness: PluginHarness
) -> None:
    store = ultralytics.home / ".3lc-training" / "projects"
    store.mkdir(parents=True, exist_ok=True)
    (store / f"{OLD_ID}.json").write_text(json.dumps(OLD_PRESET))
    with open_page(harness) as page:
        page.frame.wait_for_function(PRESETS)
        page.frame.select_option("#yolo-presets-select", OLD_ID)
        page.frame.wait_for_function(_drawn("Checkpoint: yolov5su.pt, for detection."))
        page.frame.click("[data-start]")
        page.frame.wait_for_function(READY)
        page.set("#yolo-epochs", "4")
        page.frame.click("[data-start]")
        page.frame.wait_for_function(READY)

        first, edited = page.started()
        assert first == {
            **PAGE_BODY,
            "model_family": "yolov5u",
            "model_size": "small",
            "epochs": 3,
            "batch": 8,
            "imgsz": 320,
            "extra_args": "cos_lr=True",
            "image_embeddings_dim": "3",
            "sampling_weights": True,
            "project": "Pets",
            "project_name": "Pets",
            "config_id": OLD_ID,
            # The runtime names the job by the check's title. The check ran before the click set config_id, so the
            # title has no preset name; the job's own title, from the request, has it.
            "title": "pets/train · yolov5su · Train",
        }
        assert (edited["epochs"], edited["config_id"]) == (4, ""), "a changed form"

        page.frame.select_option("#yolo-presets-select", "")
        page.frame.wait_for_function("() => !document.getElementById('yolo-train-table').value")
        values = page.frame.evaluate("() => PLUGIN_API.state.values()")
        assert values == {**PAGE_BODY, "train_table_url": "", "val_table_url": ""}, "Default settings: as it started"
        assert page.errors == []


# A table note: its text, whether it shows, and what kind it is.
NOTE = """id => { const note = document.getElementById(id);
  return [note.textContent, note.hidden, note.classList.contains('yolo-warning') ? 'warning'
    : note.classList.contains('yolo-error') ? 'error' : ''] }"""


def _run_on(page: PluginPage, target: dict[str, Any]) -> None:
    page.hub.evaluate("value => hubPort.postMessage({v: 1, type: 'event', name: 'runTarget', value})", target)


def test_a_table_the_chosen_node_cant_read_says_so_under_it(page: PluginPage) -> None:
    page.frame.evaluate("""() => { PLUGIN_API.run.checkTable = url => Promise.resolve(url.endsWith('/val')
      ? {ok: false, notes: ['The node has no credentials for s3://bucket.']} : {ok: true, notes: []}); }""")
    page.set("#yolo-train-table", TRAIN)
    page.set("#yolo-val-table", VAL)
    assert page.frame.evaluate(NOTE, "yolo-val-access") == ["", True, ""], "the run goes to this machine"

    _run_on(page, {"target": "node", "node_id": "gpu-1", "ready": True, "label": "GPU 1"})
    page.frame.wait_for_function("() => !document.getElementById('yolo-val-access').hidden")
    assert page.frame.evaluate(NOTE, "yolo-val-access") == [
        "❌ This table cannot be used on the selected node: The node has no credentials for s3://bucket.",
        False,
        "error",
    ]
    assert page.frame.evaluate(NOTE, "yolo-train-access")[1] is True

    _run_on(page, {"target": "local", "ready": True, "label": ""})
    page.frame.wait_for_function("() => document.getElementById('yolo-val-access').hidden")


def test_images_larger_than_the_model_input_say_how_copies_are_resized(page: PluginPage) -> None:
    page.frame.evaluate("""() => { PLUGIN_API.run.plan = body => Promise.resolve({
      refs: [{reach: 'copy', options: ['copy']}],
      image_resize: {eligible: true, mismatched: true, enabled: false, max_edge: body.imgsz,
        sample_sizes: [{width: 1920, height: 1080}]}}); }""")
    page.set("#yolo-train-table", TRAIN)
    page.frame.wait_for_function("() => !document.getElementById('yolo-image-copy').hidden")
    assert page.frame.evaluate(NOTE, "yolo-image-copy") == [
        "Sample images are 1920 × 1080 px. Model input: 640 px. When you start, Resize images in the copy dialog can "
        "reduce their size while keeping the aspect ratio. Resizing is off by default.",
        False,
        "warning",
    ]

    page.frame.check("#yolo-use-latest")
    page.frame.wait_for_function(
        "() => document.getElementById('yolo-image-copy').textContent.startsWith('Select a fixed table revision')"
    )

    # The note stands while the check is asked again, so the page doesn't move as the form is edited.
    page.frame.evaluate("""() => { const note = document.getElementById('yolo-image-copy'); window.flips = [];
      new MutationObserver(() => window.flips.push(note.hidden)).observe(note, {attributeFilter: ['hidden']}); }""")
    page.set("#yolo-run", "edited")
    assert _shown(page)["model"] == "", "the check is asked again"
    page.frame.wait_for_function(_drawn("Checkpoint: yolov8n.pt, for detection."))
    assert page.frame.evaluate("() => window.flips") == []

    page.set("#yolo-train-table", VAL)
    assert page.frame.evaluate(NOTE, "yolo-image-copy") == ["", True, ""], "a new train table clears it"
