# Changelog

All notable changes to `3lc-compute-plugin-yolo` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.0] - Unreleased

### Fixed

- Fixed Collect passing a Pretrained Model URL that starts with `~` to Ultralytics as typed. It
  reads the checkpoint from the home folder, as Train does.
- Fixed a preset save naming a file outside the preset folder through its id. A preset's id is
  letters, digits, `_` and `-`, and a save with any other id is refused.
- Fixed Collect no 3LC metrics failing a training once it had started ("Cannot disable collection and
  collect image embeddings.") while the form still asked for embeddings, as its defaults do, a start
  epoch or metrics on the validation table only. The check refuses it before Start and names what to
  change.
- **A run no longer sends the previous table's task.** When the train table changed, the task
  detected for the table before stayed in the form until detection answered, and for good when it
  failed, so a run started meanwhile sent it with the new table. The job now reads the task from the
  labels of the table it opens, and the page shows the check's answer for the table in the field;
  Task is chosen only for a table whose labels show none.
- **A job on a worker where YOLO can't be loaded says why.** When model discovery failed, a run died
  with "Model 'yolov8' not found in registry" while the real cause sat in the worker's log — seen
  twice on one remote node: an API key refused by the production account service, then an unwritable
  project root. The check and the job now refuse with "YOLO can't be loaded on this worker (…)" and a
  hint for the known causes, which Start shows before a run; the next check tries again.

### Changed

- **YOLO needs a Compute Service 1.4 or later and plugin SDK 0.9** (`min_service_version`,
  `3lc-compute-plugin-sdk>=0.9.0,<0.10.0`): Compute Service 1.4 is the host for SDK 0.9 plugins. It
  also needs Hub 1.3 (`min_frontend_version`), which serves the table fields and the job list.
- **A run body is the job's request, and the Assistant has a tool for it.** The body names its
  fields at the top level (`train_table_url`, `mode`, `model_family`, `model_size`, `task`, `epochs`,
  …) and any other key is refused; the check before a run answers the task, the checkpoint, the
  tables' rows and the project, and refuses a table with several label columns of the task's kind
  (two box columns, for detection) or whose labels name no classes, which failed only once the job
  had started. The Assistant's tool `train_yolo` is written from the same model. A job queued with
  an earlier version's body fails with the refusal: start it again. The run records the request it
  ran as `3LC/form`, on the tables' resolved revisions; the job reports the run as `run`, each
  epoch's validation metrics, and a summary, and a failed job says what to do instead of the
  exception's text. A latest table revision that can't be found is refused before the run, instead
  of training on the revision given; a run on the latest revision goes into the project of the table
  given when Project is empty, not the latest revision's. Image Size goes up to 8192, and Extra
  Arguments refuses `imgsz=`: the size has its own field.
- **YOLO's page is the request's fields, and stays as it was while you are elsewhere in the Hub.**
  Each field's name on the page is the parameter it sets, and Start Ultralytics YOLO starts the job
  with them as they are (the runtime's `data-start` button); the page takes their defaults and ranges
  from the model. YOLO asks to be kept (`[ui] capabilities = ["keep"]`): the tables, the model and the
  settings are there when you come back, also after a reload; Reset in its heading starts it over.
  As the form changes, the page asks YOLO what the run would do (`PLUGIN_API.state.check`) and shows
  the task the labels show (in Task's first option), the training and validation rows, and the
  checkpoint ("Checkpoint: yolov8n.pt, for detection."). Collect hides the fields only training
  uses, and classification the instance fields.
- **The model is chosen with three selects**, Model (YOLOv5u, YOLOv8, YOLO11), Size and Task, in
  place of the checkpoint list with its task badge and the Model select with one option ("YOLO").
  **The YOLOv5u checkpoints are back** (`yolov5nu.pt` … `yolov5xu.pt`, detection only), as 0.2.7
  offered them. Instance Embeddings is a number of dimensions.
- **The job list replaces the Job status and Log cards** (`<tlc-job-list>`, "YOLO jobs"): each job as
  the Queue shows it, with its progress and timing, a metric card per validation metric, its latest
  line, Open and Stop, also a job started elsewhere or one that ended while the page was away. The Log
  card's history of lines is gone. The job no longer sends the `epoch_progress` and `job_status`
  events.
- The page's help ("What YOLO collects") holds 0.2.7's header text, and the heading carries the
  Ultralytics wordmark again.
- **The license note at the top is the Hub's card** (`.plugin-license-note`, Hub 1.4), as in the
  RF-DETR plugin; the page no longer styles its own. A Hub before 1.4 shows it without the card.
- The routes `/models`, `/models/status`, `/models/{name}/params`, `/detect-task`, `GET /projects/{id}`
  and `/projects/{id}/resolve-latest` are gone: the check answers what the page asked them, and the
  preset bar lists, saves and deletes presets, and never reads one alone.

#### Presets

- **The Config bar is the SDK's preset bar.** One line at the top of the form: a select with Default
  settings and the saved presets (model, and task or mode, in the label), Save as… that opens a
  prefilled name field in the bar, and a trash icon that asks in the bar. The entry the form came from
  gains "· modified" once the form differs; picking it again reverts. A preset is a template of the
  whole form, tables included: picking one fills the form, only Save writes one, and **Train no longer
  saves into the selected config**, so a setup kept as a reference stays as it was. The "Config Name"
  field and "+ New", "Save New" and "Delete" are gone with the bar. Saved configs appear as presets
  and open as before, and the page opens as it was last left in this browser.
- **A new preset is stored as the request** (`request`), the run body's fields. A 0.2.7 config's
  checkpoint opens as its Model and Size, and its task as Task when its checkpoint names one. A version
  before this one lists a preset saved by this one by its name, and opens it as an empty form.
- The run body carries the preset's id as `config_id` only while the form is unchanged from it, and a
  run that ends records it as the preset's last use. The job's title starts with the preset's name. The
  tool `train_yolo` doesn't take it: only the page sends it.

#### Actions that cannot run yet

- **Start waits until a run can start, and says why.** Start Ultralytics YOLO stays disabled until
  there is a training table and YOLO's check answers that the run can start; the line under it and its
  tooltip name the first thing missing, led by the field it is about ("Choose a table to enable Start
  Ultralytics YOLO.", "Training table: The table can't be opened: choose a table that exists",
  "Model: YOLOv5u has only detection checkpoints: choose YOLOv8 or YOLO11", "Epochs: Value must be less
  than or equal to 1000."), in the words the job and the tool use. This replaces the "Please select…"
  alerts. A press starts one job.
- **The Training table is marked required** in the Hub's style: a red * on the label, and a red wash
  while the field is empty.

#### Other changes

- **The train and validation table fields are the Hub's table fields (`<tlc-table-field>`).**
  Browse…, or a double-click in an empty field, opens Browse Tables. It opens at the table the field
  holds and tags the table the other field holds ("Training table"), so picking validation starts
  where training is.

## [Unreleased]

- Derive the output project when the primary table changes; keep same-project settings, reset defaults across projects with Undo, and preserve explicit saved presets.


### Fixed

- Fixed Ultralytics training and collection outputs being lost when the plugin is removed or
  reinstalled. Default outputs use durable, unique worker-local folders recorded in the 3LC Run;
  named pretrained checkpoints use a separate reusable cache.
- **Table-read errors explain what failed and keep the backend cause visible.** The form explains
  that image aliases do not relocate table metadata or initialize storage access, and Start stays
  disabled with that reason. Model-discovery failures and their setup hint also appear beside the
  model picker and in Start's blocking reason.

### Changed

- The `[yolo]` extra requires `3lc-ultralytics>=0.5.4` (was `>=0.5.1`).
- Accepts plugin SDK 0.6 (`3lc-compute-plugin-sdk<0.7.0`), so the plugin's workers get SDK 0.6's
  worker: a job's outcome survives a controller that disconnects or restarts mid-run.
#### Browse panel

- **The Browse panel under Pretrained Model URL is the SDK's file chooser.** A Location line names the
  place being browsed (this machine's folder, a bucket); a path bar follows the browsing; a click opens a
  folder or picks the file; the arrow keys, Enter, Backspace and Escape work; and a double-click in the
  empty field opens it, as the table fields do.

#### Presets

- **The Config bar is the SDK's preset bar.** One line at the top of the form: a select with Default
  settings and the saved presets (model, task and age in the label), Save as… that opens a prefilled
  name field in the bar, and a trash icon that asks in the bar. The entry the form came from gains
  "· modified" once the form differs; picking it again reverts. A preset is a template of the whole
  form, tables included: picking one fills the form, only Save writes one, and **Train no longer saves
  into the selected config**, so a setup kept as a reference stays as it was. The "Config Name" field
  and "+ New", "Save New" and "Delete" are gone with the bar. Saved configs appear as presets as they
  are; the config the old bar remembered opens once more, then the page opens as it was last left in
  this browser.
- **Opened from a table**, the table replaces the preset's tables (a validation table it does not
  cover is cleared) and stays while the page is open, also when another preset is picked.
- The run body's `project_config` carries the preset's `id` and `name` only while the form is
  unchanged from it, so the job card can name it. Requires SDK 0.5.5.

#### Actions that cannot run yet

- **Start waits until a run can start, and says why.** It stays disabled until there is a train
  table, the table has been read, and a model is chosen; the line under it and its tooltip name the
  first thing missing ("Choose a train table to enable Start Ultralytics YOLO Training.", "Wait while
  the train table is read to enable …", "Choose another train table to enable …: this one could not
  be read."), with the label the button shows in Collect mode ("Start Collection"). It also waits for
  the model list, and says so when no models could be loaded. This replaces the "Please select…"
  alerts. A press sends one run request: Start stays disabled until it answers.
- **Swap ⇅ is disabled while both table fields are empty**, and says so in its tooltip.
- **The Train Table URL and Model are marked required** in the Hub's style: a red * on the label, and
  a red wash while the train table field is empty.
- `/detect-task` answers a table that cannot be read with an `error` as well as its `details`.

#### Data movement

- **The manifest declares the data a run reads.** `[runtime] data_inputs` names the train and val
  table URLs and the pretrained checkpoint in the run body, so a Hub that plans data movement asks
  where that data is for the chosen machine (this computer or a GPU node) before the run starts.
- **The "Read this data from somewhere else for this run" card.** It checked only the host's disk
  and saved an alias override with the config, which then applied to every later run of that config.
  The Hub's run dialog now asks where a table's data is when the target cannot find it, and the SDK
  worker applies the answer around the job. An override saved with an older config is ignored.
- **A train table that does not open fails the run before any weights download.** Training and
  collection opened the tables only after `YOLO()` had loaded, and possibly downloaded, the model.


#### Other changes
- **The train and validation table fields are the Hub's table fields (`<tlc-table-field>`).**
  Browse…, or a double-click in an empty field, opens Browse Tables. It opens at the table the field
  holds and tags the table the other field holds ("Train Table"), so picking validation starts where
  train is. The plugin now needs Hub 1.2.0 (`min_frontend_version`); an older Hub shows it disabled
  with an update badge.
- Lock the staged 3lc 3.5.0.dev149866 and SDK 0.5.0.20261007121635.34.1; require the staged core
  directly (`3lc>=3.5.0.dev149866,<4.0.0`, also the floor of the `3lc[pacmap,umap]` extra) and resolve
  it from the `staging` index.
- CI runs on pull requests into, and pushes to, `config-service-poc` as well as `main`.
- Training and collection runs go under the project root the job carries (`ctx.project_root_url`),
  passed as 3lc-ultralytics' `Settings.root_url` (present since 3lc-ultralytics 0.5.1, the `[yolo]`
  extra's floor).
- Require plugin SDK `>=0.5.0,<0.6.0` and lock the private POC build.
- Resolve the plugin SDK from the explicit `staging` index declared in `pyproject.toml`; developers and CI
  need only `UV_INDEX_STAGING_USERNAME` / `UV_INDEX_STAGING_PASSWORD`.
- Stamp and validate package and manifest versions together before publication.
- Manual builds publish only to private CloudRepo when explicitly requested.

### Fixed

- **A run no longer sends the previous table's task.** When the train table changed, the task
  detected for the table before stayed in the form until detection answered, and for good when it
  failed, so a run started meanwhile sent it with the new table. The task is now cleared as soon as
  the table changes, Start waits for the answer, and an answer for a table no longer in the field is
  ignored.
- **A job on a worker with no models says why.** When model discovery failed, a run died with
  "Model 'yolov8' not found in registry" while the real cause sat in the worker's log — seen twice
  on one remote node: an API key refused by the production account service, then an unwritable
  project root. The job failure now carries the discovery error and a hint for the known causes,
  discovery is retried once before giving up, and the models status route shares the same hints.

## [0.2.7] - 2026-10-07

### Changed
- The `[yolo]` extra requires `3lc-ultralytics>=0.5.1` (was `>=0.4.0`).

### Fixed
- Classification tables no longer offer instance-embedding settings, which are only
  meaningful for detection, segmentation, pose and OBB. Previously they were enabled by
  default and the run failed partway through. Configs saved with these settings still run;
  the run ignores those settings and reports that it did.

## [0.2.6] - 2026-09-11

### Fixed
- `plugin.toml` version now matches the package version. 0.2.5's release commit bumped
  `pyproject.toml` but not the manifest, which failed the release workflow's version-parity
  gate before publish — 0.2.5 never reached PyPI.

## [0.2.5] - 2026-09-10

### Added
- The run body carries the frozen training config inline (`project_config`) and `run_job`
  prefers it over the `project_id` store lookup, so a job is self-contained: a worker whose
  store does not hold the config (a fresh machine) can still run it. The store lookup remains
  the fallback for older fragments and direct API calls.
- `GET /models/status` reports how many models loaded and, when none did, why. The page shows
  that reason under an empty model dropdown instead of a blank list (seen on a bare Ubuntu
  server where OpenCV could not load libGL and the ultralytics import failed).
- On a frontend that offers a run-target data check (`PLUGIN_API.checkDataForRunTarget`), the
  training table is checked the moment it is picked and the verdict shown under the field. The
  plugin's own note yields to the host's when the host annotates table inputs itself
  (`PLUGIN_API.hostChecksTableInputs`). Frontends without these members see no change.
- The sidebar icon and the page hero carry Ultralytics' own mark and wordmark.

### Fixed
- A remembered config id that no longer resolves (404) is forgotten instead of erroring on
  every page load.
- Recording `last_run` on the saved config after a finished run is best-effort: it no longer
  fails a completed job when the store has no such config.

### Changed
- Requires plugin SDK `>=0.4.0,<0.5.0` (was `>=0.3.1,<0.4.0`).

## [0.2.4] - 2026-09-07

### Changed
- Requires `3lc>=3.3.0` (was `>=3.0.0`), so the plugin venv resolves the current 3lc release.

## [0.2.3] - 2026-08-31

### Changed
- Training jobs are launched through the SDK's `PluginJobs.start` instead of a hand-rolled
  `POST /run`. A job started from a project page with the 3LC Project field left blank is now
  stamped with that project and appears in its Queue & Progress panel (an explicit project
  still wins). When the host answers that the plugin environment is still being built (or its
  build failed), the log says so instead of tracking an undefined job id.

## [0.2.2] - 2026-08-27

### Added
- The plugin page resumes a job that is already queued or running when it is opened (or
  re-opened after navigating away): the current-job panel shows the job's status and progress
  and keeps tracking it to completion, instead of an empty "No active job." panel while the
  job continues in the Queue & Progress panel.

### Changed
- Requires plugin SDK `3lc-compute-plugin-sdk>=0.3.1,<0.4.0`, pinned without the deprecated
  `[shared]` extra (since 0.3.1 the SDK brings the `3lc` data plane itself). Job completion,
  failure and cancellation now ride
  the host's generic job channel: the 3LC run URL is published as the job's result as soon as
  the run is created (so the Queue's Open link appears mid-training), and a failed job shows
  the host's error text both in the Queue and on the plugin page. The plugin's own
  `job_completed` / `job_failed` events are gone; `epoch_progress` and `job_status` are
  unchanged.
- Missing or unknown configuration (`project_id`, model) fails the job with a clean,
  user-facing message instead of a stack-trace-prefixed one.
- The Instance Embeddings Reducer default is UMAP (was PaCMAP), matching the Image Embeddings
  Reducer default, and UMAP is now listed first in the dropdown. PaCMAP and PCA remain
  selectable; no behavior change for users who already select a reducer explicitly (#11).

## [0.2.1] - 2026-08-21

### Changed
- Packaging: added a PyPI project README (`README-wheel.md`) and tightened the distribution
  description. No functional or contract change.

## [0.2.0] - 2026-08-19

Also covers the unreleased 0.1.5 bump (#4), which was never tagged.

### Added
- The pretrained-checkpoint field uses the SDK's shared data-source picker: browse the compute
  node's filesystem (confined to operator-configured roots) instead of typing a path blind.
  The SDK's `/browse` route is mounted alongside the plugin's own routes (#7).

### Changed
- **Distribution moved to PyPI**: tagged releases publish `3lc-compute-plugin-yolo` to public
  PyPI via Trusted Publishing; the CloudRepo index (pypi.3lc.ai) is no longer needed to install
  the plugin. Manual prerelease builds keep publishing to CloudRepo for a grace period (#7).
- The plugin SDK pin is `>=0.2.2,<0.3.0`, resolved from public PyPI (the SDK's home since
  0.2.2) — no custom indexes remain besides the CUDA torch index (#7). Earlier steps on the
  way: the pin was widened to `>=0.2.0,<0.3.0` (#3), and `3lc` moved to public PyPI with the
  3.2 rust release (#5).
- The plugin presents itself as "Ultralytics YOLO" and surfaces the Ultralytics dual-license
  terms (AGPL-3.0 / Enterprise License) in the manifest and README (#4).

### Fixed
- Training jobs are attributed to the configured 3LC project in the generic Queue &
  Progress panel: the run request now carries `project_name`, which the host reads from
  the request body only — the value stored in the saved config never reached the job
  record, so jobs were hidden from every project-filtered view (#6).
- A `~`-prefixed pretrained-checkpoint path is expanded at ingress instead of reaching the
  model loader literally and failing mid-job with an opaque file-not-found (#7).

## [0.1.4] - 2026-08-07

### Changed
- The `[yolo]` extra requires `3lc-ultralytics>=0.4.0`.

## [0.1.3] - 2026-07-03

### Fixed
- The plugin manifest version and the distribution version are bumped together, so the version
  the plugin card reports matches the installed distribution.

## [0.1.2] - 2026-07-03

### Fixed
- The CUDA torch index is applied on Windows as well as Linux, so GPU-enabled installs work on
  Windows hosts.

### Changed
- The plugin SDK dependency is resolved from the public package index under its final name
  `3lc-compute-plugin-sdk` (was a git pin).

## [0.1.1] - 2026-07-01

### Added
- `3lc[pacmap,umap]` extras added to the `[yolo]` provision extra, so embedding visualizations
  work out of the box.

## [0.1.0] - 2026-07-01

First release, extracted from the `3lc-compute-plugins` umbrella into its own repository.

### Added
- The YOLO training plugin for the 3LC compute service: fine-tune YOLO detection and
  segmentation models on 3LC tables via the Ultralytics stack, with per-sample metrics and
  embeddings collected to 3LC runs. GPU-classed and venv-isolated; distributed as
  `3lc-compute-plugin-yolo`. This plugin carries the AGPL-licensed Ultralytics dependency stack
  in its own isolated venv (the reason it lives in a standalone repository).
