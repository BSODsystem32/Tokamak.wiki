🌐 **English** | [繁體中文](06-Troubleshooting-FAQ-zh-TW) | [日本語](06-Troubleshooting-FAQ-ja)

# 6. Troubleshooting & FAQ

Plain-English fixes for the most common issues researchers hit.
> **Note:** Commands below use Linux/cross-platform names (`tkm`, `tkm_audit`); on Windows you can run them as `tkm.exe` / `tkm_audit.exe`.

---

## 1. Training Loss Becomes `NaN` or `Inf`
- **Switch to `dtype: bf16`** (if you have an RTX 30/40/50 series or A100/H100, i.e., `sm_80+`). BF16 has the same exponent range as FP32 (`±3.4e38`) and rarely overflows.
- **If using FP16 (`sm_75` or quantized training):** make sure your optimizer enables dynamic loss scaling and gradient clipping:
  ```yaml
  optimizer: adamw(beta1=0.9, beta2=0.95, wd=0.01, grad_clip=1.0, loss_scale=dynamic)
  ```
- **Using a custom `defop`?** Check for `exp(large_x)` or `log(0)` or `1 / 0`. Clamp inputs safely with `min(x, 10.0)` or add `1e-6`, and verify in `tkm studio` → **Formula Lab** first.
- **Lower `--lr`** (e.g., from `1e-3` to `3e-4` for Transformers) and add `warmup=100`.

---

## 2. Out of Memory (OOM) / VRAM Exhausted
If a run fails with `cudaErrorMemoryAllocation` / `out of memory`:
- **Shrink `--batch`** (or `--seq`) and enable gradient accumulation (`--grad-accum 4`) or `checkpoint: true` in your `.tkm` file.
- **For LLM / VLM / Diffusion inference:** add `--quant w4a16 --kv-quant int8` (or `--tiled-vae --low-vram` for Diffusion).
- **Check exact static VRAM before training:** run `tkm inspect model.tkm --batch 16 --emit-arena arena.json`.
- For the full VRAM optimization playbook and hardware sizing table, see **[5. VRAM & Speed Cheat Sheet](05-VRAM-and-Speed-Cheat-Sheet)**.

---

## 3. `CUDA driver version is insufficient` (Driver Mismatch)
Prebuilt release packages already bundle the CUDA 13.x Runtime libraries (`cudart` / `cublas` / `nvrtc`), **but your system's NVIDIA display driver must still be new enough to support that CUDA runtime version**.
- Run `tkm doctor` (or `tkm doctor --json`) first to see an instant diagnosis of your GPU, driver vs. runtime version, NVRTC, and cache health, or run `nvidia-smi` and check the **`CUDA Version`** in the top-right corner.
- If it is older than the CUDA version shipped in the release (e.g., `12.x` when running a CUDA `13.x` prebuilt binary), **update your NVIDIA GPU driver** (Game Ready / Studio / Data Center driver), or build Tokamak from source against your locally installed CUDA Toolkit.
- After upgrading your driver, clear the NVRTC kernel cache once with `tkm cache-clear`.

---

## 4. FP16 vs. BF16 — Which Should I Pick?
| Mode | Hardware | Best For | Current Limitations |
| :--- | :--- | :--- | :--- |
| **`dtype: fp16`** (default) | `sm_75+` (Turing & newer) | Everything — including `W4A16`/`W8A16`, `MoE_FFN`, KV-cache & Paged KV-cache | Smaller dynamic range (`±65504`); use `loss_scale=dynamic` during training. |
| **`dtype: bf16`** | `sm_80+` (Ampere & newer) | Dense LLM / SSM / Diffusion / LoRA training with zero overflow headaches | Currently rejected at runtime if combined with `W4A16`/`W8A16`, `MoE_FFN`, dense KV-cache, or Paged KV-cache. |

---

## 5. `[TKM Shape Error]` When Loading a `.tkm` File
Tokamak checks every tensor shape before launching the GPU so you never get silent memory corruption:
- **Odd channel count:** Plasma ops, `MixPool`, and `AvgPool` use `half2` vectorization and require an **even channel count** (e.g., `32, 64, 128`).
- **Quantization alignment:** `W4A16` / `W8A16` require `group % 8 == 0`, `in_dim % group == 0`, and `in_dim % 8 == 0`.
- **Don't double-apply `Softmax`:** `SoftmaxCE`, `SoftmaxFocal`, and `SoftmaxMSE` already compute their own fused stable softmax. Do **not** place `-> Softmax` right before them.

---

## 6. First Run Takes a Few Seconds, Then It's Instant — Why?
Tokamak compiles your custom/fused kernels via **NVRTC** on the first run and saves the compiled CUBINs to a persistent local cache. Subsequent runs load directly from cache. If you upgraded your GPU driver or want a fresh compile:
```bash
tkm cache-clear
```

---

## 7. How Do I Know a Model / Custom Op Is Mathematically Exact?
```bash
# Quick GPU finite-difference calculus check
tkm numcheck

# Full two-tier engine + FP64 math audit
tkm_audit --verbose

# Strict IEEE-754 mode (no fast-math approximations)
tkm_audit --strict-ieee
```

---

## 8. Quick FAQ
- **Q: Do I need Python at all?**
  A: No! Not for training, not for inference, not for `tkm studio`, and not for `tkm_serve`.
- **Q: Can I load weights from PyTorch / HuggingFace?**
  A: Yes — `.safetensors` (single or multi-shard) and `.gguf` (v2/v3) are supported natively.
- **Q: Can I embed Tokamak in my own C/C++ project without CUDA headers?**
  A: Yes — install via `make install` (or extract the release SDK archive) and link with `pkg-config --cflags --libs tokamak` or CMake `find_package(Tokamak REQUIRED)` (`Tokamak::tokamak`). See [examples/sdk_minimal.c](https://github.com/BSODsystem32/Tokamak/blob/main/examples/sdk_minimal.c) and [docs/C_API.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/C_API.md).
- **Q: Where do I report a bug or request an operator?**
  A: Open an issue on [GitHub Issues](https://github.com/BSODsystem32/Tokamak/issues), or check [CONTRIBUTING_OP.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/CONTRIBUTING_OP.md) to add a built-in formula operator in 5 lines.
