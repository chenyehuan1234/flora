# Flora · rounds after v0.2.0

Baseline: 9cca324; old release unchanged. Replayed Chinese fixed-split workflow, ordinary train/pause/resume, and weights → full evaluation → bad-case navigation in Chromium (3/3 baseline checks). Use a synthetic browser workspace, not the operator's live runs. No deployment or cloud jobs.

| Round | Observed friction → change | Independent acceptance |
| --- | --- | --- |
| 1 | Sample inspector had no partition selector even for fixed splits. The same inspector now pages through the actual stored partition, shows global record IDs and disables training augmentations for val/test. | tests/test_preview_partition.py: exact held-out order, count, stable held-out transforms. |
| 2 | Error-review links predicted a test row but left the input index blank; Next required typing. Keep that index truthful, step through adjacent samples and prevent invalid/out-of-range requests. | tests/test_playground_ui.py: compare request index to visible input, then move one row. |
| 3 | Full saved metrics evaporated after navigating or restarting browser. Persist each evaluation against the exact weight and run snapshot, reload without rerunning, invalidate on weight rotation. | tests/test_evaluation_cache.py + test_inference, browser reload. |
| 4 | Metrics were JSON-only and headings had no portable numeric file. Added a scoped streaming CSV download excluding unfinished lines. | tests/test_metrics_csv.py: missing response, correct header / numeric values and partial-row exclusion. |
| 5 | Experiment search used invisible dataset IDs and had no way to isolate failed or queued work. Added search by dataset display name, composable status and order controls. | runFilter.test.mts: text normalization, matching all terms, status, sort and immutability. |
| 6 | A comparison was ephemeral and refreshing lost compared runs. Added an ordered, validated hash route; old URLs are unchanged. | compareRoute.test.mts and test_sweeps_ui.py: ID boundaries and an actual reload retaining both runs. |
| 7 | Queued work had no position, and a generic Stop action could race a start. Added compact ordered queue and an atomic remove-waiting-only action. | tests/test_queue_view.py and test_review_surfaces.py: stale action is refused, live queue positions and removal. |
| 8 | Frequent switching required finding the side nav, especially during keyboard editing. Added an inert bilingual navigation palette (Ctrl/⌘ K, arrows, Enter, Escape); it never starts work. | tests/test_quick_navigation.py: Chinese keyboard selection, empty match and dismiss. |
| 9 | A draft was trapped in one browser, with no direct round-trip to the CLI. Presets now saves strict YAML and imports validated recipes after confirmation; it doesn't run or trust code automatically. | tests/test_recipe_files.py: download, rejected bad YAML without draft loss, load confirmed valid YAML. |
| 10 | One dropped response made running analysis look permanently failed. Added bounded retries for polling only and transient status, without duplicating submission. | retry.test.mts and test_job_reconnect.py: deliberately drop a browser response; original job finishes and only one POST occurred. |

## Recovery and re-check

Work from a clean checkout. Rebuild with npm run check + npm run build under frontend, then use python -m pytest -q in a test virtual environment with Chromium. To focus these ten changes, run the named test files, including tests/test_browser.py for real CSV download and existing pause/resume. Python package/engine remain local-first; no paid task was used. Data or recipes that contain Python must still be inspected and explicitly trusted before execution.

## Changeset checkpoints

1 b0b983a · 2 d5bf967 (review navigation) · 3 d5bf967 and 2f326b8 (durable evaluation and stale-cache guard) · 4 5787a52 · 5 0a7d978 · 6 bc03858 · 7 c7cb157 · 8 4e5c09a · 9 ff52bb7 · 10 eb32315. Shared localization and browser assertions: 1e13308. If interrupted after these changes, do not restart them; re-run regression and the exact versioned ZIP's cold-install smoke path described in docs/ACCEPTANCE.md.
