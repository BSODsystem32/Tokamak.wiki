🌐 **English** | [繁體中文](Home-zh-TW) | [日本語](Home-ja)

# Welcome to the Tokamak Wiki

> **Philosophy:** *Scientists shouldn't have to fight CUDA, CMake, PyTorch versions, or pointer arithmetic just to test a new math idea.*

**Tokamak (`tkm`)** is a zero-dependency C/CUDA deep learning compiler and runtime. You write plain math or a short `.tkm` blueprint, and Tokamak automatically derives exact symbolic gradients, fuses kernels via NVRTC, packs VRAM into a static arena, and captures CUDA Graphs.

---

## What do you want to do right now?

| Goal | Start Here |
| :--- | :--- |
| **Try Tokamak in 5 minutes (no compiling!)** | [1. 5-Minute Quickstart](01-5-Minute-Quickstart) |
| **Turn a paper's activation / Attention / SSM formula into a fused CUDA kernel** | [2. Paper Formula → CUDA](02-Paper-Formula-to-CUDA) |
| **Copy-paste a working `.tkm` model (LLM, SSM, MoE, Diffusion, LoRA, DPO/GRPO)** | [3. Training Recipes (.tkm)](03-Training-Recipes) |
| **Run a HuggingFace `.safetensors` or `.gguf` model / start an OpenAI-compatible API** | [4. Run HF / GGUF & Serve](04-Run-HF-GGUF-and-Serve) |
| **Fit a bigger model into your GPU or squeeze more tok/s** | [5. VRAM & Speed Cheat Sheet](05-VRAM-and-Speed-Cheat-Sheet) |
| **Fix `NaN`, OOM, FP16 vs BF16, or driver errors** | [6. Troubleshooting & FAQ](06-Troubleshooting-FAQ) |

---

## Wiki vs. `docs/` — Where should I look?

- **This Wiki** is a **copy-paste cookbook** for researchers and practitioners: minimal jargon, working commands, and quick answers.
- **`docs/` in the repository** is the **exact engineering reference** (kept in lockstep with every release):
  - [SPEC_DSL.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/SPEC_DSL.md) — Complete `.tkm` grammar and all built-in operators
  - [CLI_GUIDE.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/CLI_GUIDE.md) — Full CLI flags for `tkm`, `tkm_serve`, `hf_llm_chat`, `hf_vlm_chat`, `hf_whisper_asr`, `hf_diffusion`
  - [C_API.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/C_API.md) — Embedding `libtkm` / `tkm.dll` in C/C++ apps
  - [ARCHITECTURE.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/ARCHITECTURE.md) — Compiler passes, FlashAttention-2 `mma.sync`, GDN Chunk-wise WY, and Arena internals
  - [BENCHMARKS.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/BENCHMARKS.md) — Reproducible hardware measurements
