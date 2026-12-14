# alloys

Official model recipes, reusable Metal 4 operator compositions, numerical references, qualification drivers, and model tests for **[`superalloy`](https://github.com/nero-/superalloy)**.

Mirrors `local-inference-lab/hyperflare-recipes` 1:1:
- **`alloys/recipes/`** — Per-family model compositions, checkpoint loaders, `ContinuationPool` state layouts, and static `Program` preparation (`qwen3_dense`, `gpt_oss`, `qwen4_moe`, `inkling2`, `glm53`, `deepseek41`).
- **`alloys/components/`** — Reusable Metal 4 operator wrappers consuming [`grain`](https://github.com/nero-/grain) kernels and registering `smelt` preparation requests.
- **`qualify/`** — End-to-end numerical and poisoned-scratch replay qualification suites comparing Python reference execution against zero-Python Rust `forge` replay.

See [`superalloy/PLAN.md`](https://github.com/nero-/superalloy/blob/main/PLAN.md) for the staged model ladder and hard gates.
