# alloys

Model recipes and reusable operator compositions for `superalloy` (1:1 mirror of `hyperflare-recipes`).

## Ownership Boundary

- `alloys` owns model math, checkpoint key mapping, model-card sampling defaults, `ContinuationPool` layouts, reusable operator wrappers (`alloys/components/`), speculative wiring (`DFlash2`, `DSpark`, MTP), numerical references, and qualification suites (`qualify/`).
- Core `smelt` (in `superalloy`) owns model-independent preparation, tuning, storage lifetime planning (`CoreStorage`), `MTL4Archive` export, and strictly the 13 `forge`-ABI interface modules (`capacity`, `collectives`, `completion`, `engram`, `grain_sampling`, `logprobs`, `ngram_delivery`, `readiness`, `sampling`, `state`, `state_transfer`, `vision_delivery`, `vision_state`), enforced by `superalloy/tests/preparation/test_core_boundary.py`. `smelt` and `grain` must never import `alloys`.
- `grain` (leaf repo) owns the MSL 4.1 (`MTLLanguageVersion4_1`) + `MetalPerformancePrimitives` GPU kernel implementations. `alloys` depends on `smelt[prepare]` (plus `superalloy_crucible`) and `grain`, passing official `Recipe` tuples explicitly to `smelt.cli.main(...)` without plugin discovery.

## Non-Negotiable Rules

- **Preserve checkpoint precision and calibrated scales.** Any lossy precision trade (e.g., `--target-head-quantization mxfp8`) must be opt-in and quality-gated (KL, top-1, downstream evals).
- **No environment-variable behavior toggles.** Configuration belongs in recipe declarations, config files, or CLI flags.
- **No model-specific branches in `forge`.** Express cache geometry, continuation rows, and capacities strictly through `PreparedContract` data.
- **Qualification requires real replay parity:** full prefill vs. chunked prefill + decode, inactive-row sentinels, rollback, mixed steps, and poisoned scratch.
