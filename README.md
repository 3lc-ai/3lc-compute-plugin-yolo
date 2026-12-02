# 3lc-compute-plugin-yolo

The **Ultralytics YOLO training** plugin for the [3LC compute service](https://github.com/3lc-ai) —
fine-tune [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) models on your data with
live metrics, SocketIO progress, and experiment tracking.

## YOLO settings and MCP

The Hub form and MCP tools both submit settings to the plugin's `POST /configuration` endpoint.
Edit the field definitions in `src/tlc_plugin_yolo/fields.py` or validation in `configuration.py`.
After a schema change, run `python scripts/mcp_manifest.py` in the plugin environment.
The configuration tests check that the packaged MCP declaration matches the schema.

## Licensing

A standalone, venv-isolated plugin distribution, licensed **AGPL-3.0-only**: this plugin links
`3lc-ultralytics` (Ultralytics YOLO, AGPL-3.0), so the distributed work must itself be AGPL-3.0.

Ultralytics YOLO is dual-licensed: free under
[AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) for use that complies with
its open-source terms, while commercial use beyond those terms requires a paid
[Ultralytics Enterprise License](https://www.ultralytics.com/license). It is the user's
responsibility to ensure their use of Ultralytics YOLO through this plugin is appropriately
licensed. The plugin's UI displays this notice prominently.

## How it's consumed

The host never installs this distribution into its own venv. It is delivered through any of the
three plugin Sources, all converging on the same out-of-process worker in a managed venv:

- **Folder Source (dev):** point the service at this repo's `src/`
  (`--plugin-dir ../3lc-compute-plugin-yolo/src` or `TLC_COMPUTE_EXTERNAL_PLUGIN_DIRS`). Provisioning runs
  `uv sync --extra yolo` against this repo.
- **Index:** `3lc-compute-plugin-yolo[yolo]==<ver>`.
- **GitHub:** `github:3lc-ai/3lc-compute-plugin-yolo@v<ver>`.

The heavy stack (`torch`, `3lc-ultralytics`) lives behind the **`[yolo]` extra** named by
`runtime.provision_extra` in `src/tlc_plugin_yolo/plugin.toml` and is installed **only** into the
plugin's provisioned venv — never the host venv. The base dependencies are the SDK and core floors only.

## Dev setup

```bash
uv sync --extra yolo     # exactly what the host provisions into the plugin's venv
uvx --from 'ruff>=0.15,<0.16' ruff check .
```

To develop against a sibling `3lc-plugin-sdk` checkout, override its source **uncommitted**:

```toml
# pyproject.toml [tool.uv.sources]  (local dev only — do not commit)
3lc-plugin-sdk = { path = "../3lc-plugin-sdk", editable = true }
```

The plugin contract and author guide live in
[`3lc-plugin-sdk`](https://3lc-ai.github.io/3lc-plugin-sdk/).

## Staged SDK and publishing

The staged `3lc` core and SDK 0.7 are not on PyPI yet; `pyproject.toml` routes both to the private
staging index. Set the index credentials in your shell before `uv sync --locked --group dev`
(keep tokens out of source files); nothing else is needed:

```bash
export UV_INDEX_STAGING_USERNAME="<staging index username>"
export UV_INDEX_STAGING_PASSWORD="<staging index token>"
```

Run the Release workflow manually for a verified build artifact. Set `publish=true` to
upload it to the private staging index; publishing is disabled by default. Staged builds are
pre-releases numbered `X.Y.Z.devN`, where `X.Y.Z` is the version in `pyproject.toml` and `N` is the
workflow's run number times 100 plus the run attempt, for example `0.3.1.dev4201`; the distribution
and every plugin manifest get the same version. They sort below the `X.Y.Z` release and above earlier
`X.Y.Z.devN` builds, and a re-run gets a version of its own. Being pre-releases, they satisfy a
requirement only when it names a pre-release or the resolver allows pre-releases, so a consumer
usually pins the exact build (`==0.3.1.dev4201`).

In source the plugin requires the lines it builds against (`3lc>=3.5.0.dev0`,
`3lc-compute-plugin-sdk>=0.7.0.dev0`). Public PyPI publishing is a separate `v*` tag flow: the
release job writes the release floors (`>=3.5.0`, `>=0.7.0`) with `scripts/release_floors.py` and
refuses to publish until those versions are released on PyPI, so release 3lc and the SDK first and
push the plugin tag only once their PyPI uploads have finished. Right after an upload PyPI can still
answer 404 from its cache; rerun the job then. Before tagging, drop the staging sources for 3lc and
the SDK from `[tool.uv.sources]` and relock, so the release is tested with the released versions; the
release job refuses a `uv.lock` that takes either from another index. After the tag, raise `version`
in `pyproject.toml` and the plugin manifest on `main`: a staged run refuses a version that is already
tagged, since its `X.Y.Z.devN` would sort below the release. The steps are listed at the top of
`.github/workflows/release.yml`.
