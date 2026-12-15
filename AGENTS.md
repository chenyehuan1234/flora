# Flora • coding & continuation

SPEC.md is the original master spec; do not rewrite it. User selected style 04 (Flora).
Ship a dark-first neutral Flora workbench plus the light-paper variant, serif display
type, a restrained violet accent and the same organic parametric folds. Six workspace
destinations, 40 px telemetry bar; no piles of tags. Use tabular monospaced metrics.

- Engine must never import backend/FastAPI. Control plane never imports torch.
- Define typed requests and fixtures before implementation. Keep backend routes <300
  lines/file, target <400 lines for individual Python/TSX files. Small commits only.
- Treat local model and dataset hooks as trusted code, not untrusted uploads.
- Never launch billable compute, synchronize private data or kill arbitrary PIDs in CI.
- Include a real CPU train, pause/resume, prediction, browser journey and packaging test.
- Update this log and docs/ACCEPTANCE.md alongside implementation. Record boundaries
  honestly: a dry plan, mocked driver or CPU measurement is not a remote/GPU validation.

## Current checkpoint · local v0.1.0

All four local phases exercised. See docs/ACCEPTANCE.md for scope and measurements.
The log below is historical: earlier “next” notes have been superseded. Do not change SPEC.md.

1. From a release, run `python tools/check_package.py` before edits. To launch, see
   README.md: Flora.cmd on Windows, `sh Flora.sh` on POSIX. Choose CPU by default;
   never replace an existing GPU install without first consulting the operator.
2. For source checkout, `cd frontend && npm ci && npm run check && npm run build`.
   From the root, `python install_flora.py --test`, activate the generated .venv,
   `python -m playwright install chromium`, then `python -m pytest -q`. Last full
   suite: 94 passed, no skips; 3 separate Node tests. Never test on a live workspace.
3. Regenerate contracts with `python tools/contracts.py`, then `npm run contracts`
   inside frontend. Check git diff. Add backend schema and tests before UI work.
4. Before release, run the Ruff commands in docs/ACCEPTANCE.md; use a clean local
   checkout, `python tools/release.py OUT.zip`, extract to a fresh directory, verify
   checksums, install the test profile and run `python tools/check_package.py --smoke`
   in the installed POSIX environment with 8765 unused.
5. Remaining verification is environment-dependent: Windows native / MPS / CUDA,
   physical NVML, true multiprocess data loading, a consented Modal workspace,
   Kaggle authentication and an external SSH endpoint. Loopback/doubles are not
   proof of those target deployments. Do not queue public or billable work in CI.

## Log
- Intake: SPEC.md committed verbatim. Build Phase 1 contracts, isolated CPU loop and UI first.
- Phase 1: Pydantic RunConfig/Source/Metric/ProcessState and BaseRunner. Next implement deterministic digits and training. Re-run: python -m pytest tests/test_contracts.py.
- Phase 1: frontend dependencies installed. Next UI after API contracts. Re-run: cd frontend && npm ci.
- Phase 1: 14 data/contract tests pass. Re-run: python -m pytest tests/test_data.py tests/test_contracts.py. Next: PyTorch model and transform pipeline.
- Phase 1: custom model + synthetic batch preflight tested (params, per-layer shapes, MACs and failure location). Replay: python -m pytest tests/test_models.py. Next: trainer and exact recovery.
- Phase 1: CPU checkpoint vs uninterrupted (dropout, flip, EMA, uneven accumulation, stale metric tail) produced equal events/weights; run python -m pytest tests/test_training.py. Next CLI process controls and API.
- Phase 1: CLI worker and local process group controls; job envelope. Re-run python -m pytest tests/test_process.py. Next API controls.
- Phase 1: LocalRunner separate CLI process pause/resume passed. API request/response schemas, metadata migration and tests defined. Next scheduler and local endpoints; run python -m pytest tests/test_api.py.
- Phase 1: serial train lane, isolated analysis jobs, NVML and host telemetry. Next local HTTP/WebSocket endpoints and API acceptance.
- Phase 1: loopback API/CSRF, WebSocket replay, job and run controls, OpenAPI → TS. API tests passing including real pause/resume and full metric replay. Re-run: python -m pytest tests/test_api.py; python tools/contracts.py && (cd frontend && npm run contracts). Next React.
- Phase 1: generated TS bindings, session-aware client and Flora dark/light component tokens. Next: workbench and runs pages; frontend npm run build once entry is wired.
- Phase 1 UI: responsive six-item rail/40px global bar, Flora signature redrawn as parametric curves, real run list. Next interactive composer and editor.
- Phase 1 UI: offline Monaco Python and YAML workers, architecture preflight, optimizer/AMP controls and reusable presets. Next monitoring and browser acceptance.
- Phase 1 UI: cursor-aware live charts, EMA/log scaling, virtual ANSI logs, run inspection and process controls. Next host/system view and connect shell.
- Phase 1 UI: production TypeScript and Vite build passed. Browser journey defined; testing Chromium availability and fresh-workspace session next (python -m pytest tests/test_browser.py). Datasets and Playground contents expand in Phase 2.
- Phase 2 preparation: local index and typed result contracts, synthetic tests before implementation. Browser dependency fallback in progress. Next: local path index + preview; python -m pytest tests/test_local.py.
- Phase 2 readers: offset-based tabular files, COCO/YOLO box and polygon rasterizers. Next: immutable local index, verify changed files on resume, inspect real transforms.
- Phase 2: local index and transform preview pass 9 synthetic tests incl. bad data, source mutation guard and 256-pixel segmentation checks. Re-run: python -m pytest tests/test_local.py. Next: live Chromium proof and provider transports.
- Phase 1 Chromium: live custom-model UI → dry-run → pause → resume → 115 steps, refresh/curves/logs, 390px all routes and desktop passed. Preserve spatial layout in default scaffold and re-test its Digits accuracy. Repeat python -m pytest tests/test_models.py tests/test_browser.py in Chromium.
- Phase 2 transport contracts: Range/200 restart, bad hashes, unsafe ZIP members, fake HF/Kaggle/torchvision provider boundaries. Next implement SDK paths and exercise public, credential-free access where available. Re-run python -m pytest tests/test_hub.py.
- Phase 2: 7 transport tests pass, including SDK mocks, range/checksum and archive traversal. Live MNIST public download is separate. Next: strict result schema and Datasets import/preview UI.
- Verified a real unauthenticated torchvision CLI import: MNIST training partition, 60,000 records, 0 corrupt/0 missing, split 48,000 / 6,000 / 6,000. The controller now uses an in-memory pending lane (no scan of old jobs each tick), background status, cancel and retry. API tests pass; next: real embedding map and dataset UI.
- Typed import job results, progress and failure structures exported to the frontend; blocked, downloading and stopped states survive browser refresh. Re-run python -m pytest tests/test_api.py.
- Phase 2: raw PCA and t-SNE map worker API; labels are not fitted and are only used for color. Projection point indices matched real Digits labels (tests/test_projection.py). Next inspector and browser tests.
- Phase 2 provider tests: frozen head, trainable LoRA low-rank paths, tiny local BERT, real timm and torchvision ResNet-18 forwards. Next implement adapters then run python -m pytest tests/test_providers.py.
- Phase 2 Datasets: real t-SNE, 12 image previews, live transform resize, local CSV import and ByteBloom selection verified in Chromium (tests/test_data_ui.py). Next: model adapters and weights.
- Phase 2 adapters: five tests passed with real torchvision/timm ResNet18 forward, local small Transformers BERT round-trip, frozen head and nonzero LoRA updates. Next: weights provenance, inference, eval. Run python -m pytest tests/test_providers.py.
- Model library UI: local catalog search, optional explicit Hub lookup, pretrained switch, rank and frozen backbone. Production TypeScript and Vite build pass. Next: browser library acceptance.
- Phase 2 weights: strict prediction, bad-case, evaluation and annotation contracts plus provenance, text/image/tensor, Grad-CAM, confusion and download tests. Next: python -m pytest tests/test_inference.py after worker and routes.
- Weight URLs: inspect saved last/best/safetensors metadata without importing torch, annotate in SQLite, restrict file downloads to known weight names. Next run prediction and asset contract tests.
- Phase 2 inference: 5 tests passed (tests/test_inference.py). Last/EMA and best loaded with provenance verification, real Grad-CAM, image/text/tensor prediction, all-test confusion and micro ROC/PR, annotation and file access guard. Next: visible Playground journey.
- Epoch examples now have explicit typed image, mask, text and prediction contracts. Evaluation matrix download is scoped to the chosen run.
- Phase 3: search axes, safety bounds and trial result contract. Tests specify invalid domains, random without replacement, and serial real Grid/Optuna runs. Next: persistent scheduler integration and compare view.
- Phase 3 backend: bounded Cartesian and seeded random search, Optuna TPE refit from persisted objectives, one trial at a time. Eight tests passed including two real CPU training jobs per Grid/Optuna group. Re-run python -m pytest tests/test_sweeps.py. Next: sweep and comparison UI.
- Phase 2 Chromium acceptance: browsed torchvision, trained, inspected epoch gallery, edited weight star/notes, predicted test #8 and viewed Grad-CAM, evaluated all 180 rows and reopened a bad case. Public Hugging Face text import succeeded for 8,530 examples. Re-run python -m pytest tests/test_playground_ui.py. Next sweep UI.
- Phase 3: Chromium submitted two trials from Train, reopened the sweep, overlaid both runs, verified lr differences, switched metric and validation/log axes. Re-run tests/test_sweeps_ui.py. Next: remote transfer and controller safeguards.
- Phase 3 remote contract: offline transfer and GPU estimate, explicit confirmation, immutable bundle, test peer pause/resume, unsafe path rejection. No real cloud invocation. Next: implement and run tests/test_remote.py.
- Phase 3 peers: tests/test_remote.py passed 4 checks, including a fresh isolated Python peer and archive restore after pause/resume, restricted dataset scope, estimate and confirmation checks. No external endpoint contacted. Next Modal SDK boundary and remote cancellation.
- Phase 3 tests: declare a real Modal SDK function without entering App.run, plus a temporary local volume/queue test double that must train and retrieve artifacts. Next implement and run tests/test_modal.py.
- Phase 3 Modal: real SDK declaration (no App.run), queue + volume double exercised full CPU train/retrieve/commit. Tests test_modal.py passed 2; cloud execution intentionally unverified. Remote monitor launch requires explicit transfer approval. Next: UI quote, ownership-checked cleanup.
- Protected stop acceptance: reject unrelated PID or wrong birth time, then allow stopping this workstation’s child only. Next add schema, identity check and UI.
- Phase 3: tests/test_owned.py and tests/test_api.py passed 5 checks. Stop requires an exact subprocess owner and start time. An unrelated process cannot be stopped by PID. Next: verify browser safeguards.
- Phase 3: tests/test_compute_ui.py passed local browser review of a Modal quote; GPU changes reset confirmation. No transfer. Next: Phase 4 parity-checked exports, timing, SSH loopback, media and clean-package tests.
- Phase 4 contracts: deploy outputs report parity, SHA-256 and synchronized batch timing. CPU LoRA export tests cover all formats, both batch shapes and a restricted downloadable path. Next: implement and run tests/test_deploy.py.
- Phase 4: 5 tests/test_deploy.py passed. Folded LoRA for ONNX Runtime and TorchScript and preserved trainable keys in Safetensors; batch 1+2 parity, download guard and synchronized batch timing passed. Next: browser deployment and SSH.
- Phase 4 SSH acceptance first: synthetic keys, POSIX loopback fixture restricted to the known peer script and package paths. Must train over real SSH/SFTP and reject unknown hosts. Next implement, then run tests/test_ssh.py.
- Phase 4 browser: train → ONNX → verify downloaded SHA-256 → measure native batch 1/8/32 (tests/test_deploy_ui.py). Switched tiny Max Diff to scientific notation after visual QA, rerender in final run. Next: SSH loopback.
- Phase 4: 2 tests/test_ssh.py passed on loopback, including actual POSIX worker and unknown host refusal. No external credentials or cloud resources used. Next: qualitative hook, segmentation and CPU acceleration acceptance.
- Phase 4 media tests: train a two-epoch semantic model, evaluate held-out pixel count, check validation PNGs, optional generate_samples isolation and CPU bfloat16. Next implement and run tests/test_media.py.
- Phase 4 media: trained, predicted, evaluated and wrote epoch overlays + generated matte using a model hook. CPU bf16 and resume tests passed. Next: clean venv and production checks, extra coverage for YAML/presets and telemetry.
- Browser load acceptance: tests/test_editor_ui.py passed YAML/preset round-trip and synthetic 12k metrics + 100k ANSI lines, filter, SHA-256. Avoided repeated metadata fetch per history page; refresh gallery each validation. CPU torch.compile passed. Next: performance and install QA.
- Data performance: bounded per-worker 64 MiB Arrow cache, single-row conversions, memoized immutable index. 17 local and provider tests passed. Next: verify full MNIST epoch and packaging.
- Addressed a DataLoader stall on restricted IPC hosts. Refuse an unsupported descriptor-sharing path and log effective workers. New regression and full MNIST train/validation epoch passed; see docs/ACCEPTANCE.md.
- UI hardening: removed link parsing from untrusted log lines, numeric SGR only. 3 Node tests and production/all npm audits passed. Next: format sources, compare checks, package test.
- UI formatting only: formatted all maintained frontend sources (not generated contracts). Largest TSX = 351 lines. Fresh Python environment: 79 non-browser tests, 0 failures. Next: expanded telemetry and final package checks.
- Defined reproducible lint rules and centralized browser fixtures in tests/conftest.py. Next: isolated and browser regression in a clean venv.
- Import and formatting cleanup: engine only. Recheck with ruff check and full acceptance.
- Import and formatting cleanup: backend only. Recheck with ruff check and full acceptance.
- Reconnect QA: replay from a mid-JSON or mid-Unicode offset resets cleanly; partial final lines are not busy-polled. tests/test_events.py passed.
- Engine: LoRA keeps the actual Conv/Linear layer in dry-run MAC counts. Configured shape is respected in both preflight and training. Deliberate constant-loss model stopped at epoch 2/6 with only one Best and Last. Re-run tests/test_models.py and tests/test_training.py.
- Telemetry: unavailable device indices and unsupported sensors no longer obscure accessible GPUs. tests/test_hardware.py exercised two synthetic indices, power conversion, PCIe and process deduplication. Physical NVML still not verified.
- Setup: project-local venv installer plus Windows and POSIX launchers, guarded browser open after listen, reproducible default YAML and custom model examples. Next: verify each in a clean extracted release.
- Packaging: tracked-source allowlist, production assets with dependency/font notices, SHA-256 inventory and revision. Fresh Chromium suite passed all 8 browser workflows. Next: independent extracted installation and complete regression.
- Provenance: each run now includes a SHA-256-pinned engine-source.zip built from the same explicit module list used in remote packaging. Dataset hook copy is verified. Tests snapshot/remote/modal/ssh passed 10 checks. Keep SOURCES aligned with future modules. First package installed with install_flora.py, pip check passed, 92 CLI steps completed.
- API and inspector: expose only present allow-listed files, including code archive, environment and hook snapshots. tests/test_api.py passed 4 checks. Next: full regression and final ZIP.
- Unified dataset choice across Datasets and Train: clear old data hooks and shapes, select a matching native model, preserve explicitly chosen custom source, reset trust. Tested npm run check and production build. Next: full clean acceptance.
- Added standalone SHA-256 verifier and opt-in test of the packaged POSIX launcher, source download and Grad-CAM on an empty private workspace. Run python tools/check_package.py --smoke after setup with test dependencies.
- Added Chinese instructions for first launch, Windows GPU provisioning, CLI, local data formats, trusted code, remote opt-in, costs and restore. Next: finalize acceptance evidence and verify the distributable.
- Train: explicit accessible label. Rechecked importing labels.csv, selecting ByteBloom, then switching back to Digits / PetalNet via python -m pytest tests/test_data_ui.py (passed).
- Hardened uPlot startup for invalid POSIX language tags without changing browser globals. npm run check (3 tests), production build and tests/test_browser.py::test_non_bcp47_system_locale passed. Next: complete regression and installed release smoke.
- Replaced planning-only entries with a Chinese acceptance matrix distinguishing real CPU, public data, loopback SSH, test doubles and external checks. Attached the tested Python dependency versions for diagnostics, not a cross-platform lock. Next: packaged launcher, clean rebuild, full test count.
- Clean release rebuild: source-only Tailwind scanning prevents bundled JS from contributing stray utility classes on a non-Git extraction. Fresh npm ci, TypeScript and three unit tests passed; npm audit reported zero vulnerabilities. All 24 production artifacts match the tested UI SHA-256 values byte-for-byte in both builds.
- Packaged Linux installation: executed the release .venv and Flora.sh broker on an empty temporary workspace; Digits → start → chart → download and inspect engine-source.zip → Grad-CAM passed. CLI example init / preflight / train / status / predict / evaluate / ONNX / benchmark run independently (4 epochs / 92 steps). Added a specific wait for the success toast to leave before recording the inference screenshot; repeated test_playground_ui passes.
- Local v0.1.0 gate: fresh dependencies, 94 pytest checks, 3 Node tests, contract regeneration, lint, clean UI rebuild, package integrity, CLI and installed browser smoke all passed. See the current checkpoint above for repeat commands and the remaining external matrix.
- Added non-reloading en/zh-CN preference and local persistence. All UI strings are display-only; translated status labels and choice values are separate from machine keys. See tests/test_language_ui.py for the bilingual browser journey.
- Localized dataset library, model studio, training editor, experiments, inference, monitoring, trusted-code prompts, and known job diagnostics. Leave CLI/YAML, data identifiers, user data, and raw logs intact.
- Bumped the local release to 0.1.1. Added real Chinese Chromium acceptance for browser default, bilingual persistence, dataset import + failure, model preflight, real train and inference, and narrow layout. No schema migration or changes to user-owned names, dataset paths, YAML, model source or original logs.
- v0.1.1 locale acceptance: Chinese browser integration passed independently. Repeated an old v0.1.0 inference from the old Last checkpoint and verified unchanged YAML; original release and all engine/API files are byte-identical. See the localized acceptance section for the browser commands and limits.
- v0.2.0 Phase 1: fixed split column with optional unique ID and explicit train-only holdout. Split membership is immutable and checked against the version; existing Source fingerprints do not change. First 14 fixed-split/snapshot/transfer tests passed.
- v0.2.0 Phase 2: wired fixed split and split counts into the importer, model shelf and library search into Models/Train, workspace-scoped local drafts and first-run/inline preflight. Use tests/test_workflow_v2.py for UI acceptance and examples/prepare_imdb.py for the public archive.
- v0.2.0 safety pass: explicit official_split now refuses the random importer; tampered membership fails before the run snapshot is created. Removed duplicate native picker, and ask before replacing custom code from the new shelf. User workflow and IMDb recipe are in docs/WORKFLOW-020.md.
- Official IMDb acceptance: all 50,000 entries imported; lock lengths 22500/2500/25000 and verify the original test IDs and ordering. The bundled example completed one CPU epoch of 176 steps and all 25,000 held-out predictions. Real UI regression for model browser, local draft, fixed split and narrow screens passed. See docs/ACCEPTANCE.md and docs/WORKFLOW-020.md.
- v0.3 round 1: sample partition selector verified with deterministic held-out transforms; see docs/ITERATIONS.md. Restore/checkpoint commands remain in the current section below.
- v0.3 rounds 2 and 3: synchronized reviewed test index plus adjacent navigation; persistent result bound to weight and snapshot SHA. Cache/inference verification passed; browser acceptance covers each interaction.
- v0.3 round 7: actual FIFO visibility with a queued-only removal under scheduler lock. Stale removal cannot kill an active run; unit and live Chromium queue verified.
- v0.3 round 8: bilingual keyboard navigation passed in Chromium (Chinese text search and Escape); no quick actions start jobs.
- v0.3 round 9: Chromium downloaded portable YAML, rejected malformed config, and restored a confirmed valid recipe without starting a run.
- v0.3 round 10: interrupted GET recovered with one POST in Chromium. Targeted Node assertions cover retry caps, auth errors and superseded requests.
- v0.3 release pass: versions, guided fixtures scoped to startup state, and a complete reproducible run of all ten rounds. See docs/ITERATIONS.md for recovery steps and current verification.
- v0.3 evaluation follow-up: key the browser query by the current weight stamp so it cannot paint the cached report of a former Last file while the API verifies the new SHA.
- Final QA: returning from a reloaded comparison fetches the run list asynchronously. Wait for exactly two checked items instead of asserting on the pre-fetch DOM. Re-run full regression on the exact final bundle.

## v0.4.0 signed Windows updates
- Release distribution: stable public GitHub Release, independent pinned Ed25519 key. Private signing keys never enter the repository, release artifacts, workspace, or logs.
- Package the clean checkout; sign locally with tools/sign_release.py and verify separately. In-app update may never replace a workspace, change the Python environment, or migrate a different workspace schema.
- Windows installs into a side-by-side verified tree and activates only after a healthy restart. Test browser entry, static packaging, rollback, raw API fixture, and do not claim remote or native-Windows checks without evidence.
