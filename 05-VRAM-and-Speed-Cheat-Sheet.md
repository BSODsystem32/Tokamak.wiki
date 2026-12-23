🌐 **English** | [繁體中文](05-VRAM-and-Speed-Cheat-Sheet-zh-TW) | [日本語](05-VRAM-and-Speed-Cheat-Sheet-ja)

# 5. VRAM & Speed Cheat Sheet

Out of VRAM? Want faster tok/s or step times? Pick the right knob below — **no C/CUDA changes required**.

---

## Running Out of VRAM? (Training)

| Knob | How to Enable | What It Does |
| :--- | :--- | :--- |
| **Gradient Checkpointing** | Add `checkpoint: true` (or `layer x 6 checkpoint: { ... }`) in `.tkm` | Rematerializes activations during backward inside CUDA Graphs; cuts activation VRAM drastically. |
| **Chunked SoftmaxCE** | `FC(vocab, tie=emb) -> SoftmaxCE(chunk=256)` | Never materializes the full `[B*Seq, Vocab]` logits tensor in VRAM (huge savings for 128K+ vocabularies). |
| **Gradient Accumulation** | `optimizer: adamw(..., accum_steps=4)` | Keeps effective batch size large while shrinking micro-batch VRAM. |
| **QLoRA (`W4A16` + LoRA)** | `quant: w4a16(group=128)` + `lora: r=16, alpha=32` | Compresses frozen base weights to 4-bit and allocates zero base gradients/optimizer states. |
| **Inspect Your Arena** | `tkm.exe inspect model.tkm --batch 16 --emit-arena arena.json` | Shows exact static VRAM footprint and peak liveness before you even start training. |

---

## Running Out of VRAM? (Inference)

| Knob | Flag / Setting | What It Does |
| :--- | :--- | :--- |
| **4-bit / 8-bit Weights** | `--quant w4a16` or `--quant w8a16` (and `--emb-quant w8a16`) | Shrinks weight VRAM by ~3–4× with fused PTX `lop3` dequantization. |
| **Quantized KV-Cache** | `--kv-quant int8` or `--kv-quant int4` | Cuts long-context KV-cache VRAM by 2×–4× (uses Warp Split-KV decoding). |
| **Paged KV-Cache** | `--paged-kv --max-batch 8 --kv-blocks 256` (`tkm_serve`) | Eliminates KV fragmentation and shares prompt prefixes via Copy-on-Write. |
| **MoE Host Offload** | `--moe-offload` (or `offload=host` in `.tkm`) | Streams inactive MoE experts from pinned host RAM with 2-stream double-buffering. |
| **Diffusion Low VRAM** | `--tiled-vae --low-vram` (`hf_diffusion`) | Tiles VAE decoding for 1024×1024+ images on 6 GB GPUs. |

---

## Squeezing Maximum Speed

1. **Use powers of 2 / multiples of 16 for dimensions:**
   - FlashAttention-2 `mma.sync` 64×64 fast path activates on `sm_80+` for `head_dim ∈ {64, 128}` (others use WMMA fallback).
   - `W4A16` / `W8A16` fast GEMV paths require `in_dim % 32 == 0` (and `group % 8 == 0`, `in_dim % group == 0`).
   - GatedDeltaNet Chunk-wise WY Tensor Core path activates for `Seq >= 32` and `d <= 128`.
2. **Don't benchmark with browsers or heavy apps open:** On Windows WDDM, Chromium/Edge GPU compositing steals SM cycles and DRAM bandwidth. Close GPU-heavy apps before measuring.
3. **Run the built-in benchmark suite:**
   ```bash
   tkm.exe bench       # Quick reference benchmark
   tkm.exe bench-all   # Full suite across reference models
   ```
4. **Want to know if you're compute-bound or memory-bound?**
   - **LLM single-token decode (`batch=1`)** is almost always **VRAM bandwidth-bound** — use `--quant w4a16` + `--kv-quant int8` (or `--draft-model` speculative decoding) for the biggest speedup.
   - **LLM prefill & training** are **Tensor Core compute-bound** — keep `Seq` and `batch` large enough to saturate SMs, and prefer `dtype: bf16` on `sm_80+` GPUs when training dense models.

See [docs/BENCHMARKS.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/BENCHMARKS.md) for official numbers and methodology.
