# alloys

Model recipes and reusable operator compositions for `superalloy` (1:1 mirror of `hyperflare-recipes`).

## Ownership Boundary

- `alloys` owns model math, checkpoint key mapping, `ContinuationPool` layouts, reusable operator wrappers (`alloys/components/`), speculative wiring (`DFlash2`, `DSpark`, MTP), numerical references, and qualification suites.
- Core `smelt` (in `superalloy`) owns model-independent preparation, tuning, storage lifetime planning (`CoreStorage`), `MTL4Archive` export, and the 14 `forge`-ABI interface modules. `smelt` must never import `alloys`.
- `grain` owns the MSL 4 + `MetalPerformancePrimitives` GPU kernel implementations.

## Non-Negotiable Rules

- **Preserve checkpoint precision and calibrated scales.** Any lossy precision trade (e.g., `--target-head-quantization mxfp8`) must be opt-in and quality-gated (KL, top-1, downstream evals).
- **No environment-variable behavior toggles.** Configuration belongs in recipe declarations, config files, or CLI flags.
- **No model-specific branches in `forge`.** Express cache geometry, continuation rows, and capacities strictly through `PreparedContract` data.
- **Qualification requires real replay parity:** full prefill vs. chunked prefill + decode, inactive-row sentinels, rollback, mixed steps, and poisoned scratch.
