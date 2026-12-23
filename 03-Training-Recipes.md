🌐 **English** | [繁體中文](03-Training-Recipes-zh-TW) | [日本語](03-Training-Recipes-ja)

# 3. Copy-Paste Training Recipes

Pick the architecture closest to your experiment, save it as a `.tkm` file, and run `tkm.exe run <file.tkm> --batch 16 --steps 100`.

---

## Recipe 1: Modern Llama / Qwen-Style Transformer (BF16 + AdamW + Cosine LR)

```yaml
input: tokens 1x128
dtype: bf16
prng: pcg32
optimizer: adamw(beta1=0.9, beta2=0.95, wd=0.01, grad_clip=1.0, loss_scale=dynamic, accum_steps=4, sched=cosine, warmup=50, total_steps=1000, min_lr_ratio=0.1)

flow:
  emb: Embedding(vocab=4096, c=256)

  layer x 4: {
    attn: {
      branch: RMSNorm(1e-5) -> {
        q: FC(256, bias=false) -> RoPE(theta=10000)
        k: FC(64, bias=false)  -> RoPE(theta=10000)
        v: FC(64, bias=false)
      } -> GQA(q=4, kv=1, d=64, causal=true) -> FC(256, bias=false)
      skip: Identity
    } -> Add

    ffn: {
      branch: RMSNorm(1e-5) -> {
        gate: FC(768, bias=false) -> SiLU
        up  : FC(768, bias=false)
      } -> Mul -> FC(256, bias=false)
      skip: Identity
    } -> Add
  }

  norm: RMSNorm(1e-5)
  head: FC(4096, tie=emb, bias=false) -> SoftmaxCE
```

---

## Recipe 2: Hybrid SSM (`GatedDeltaNet`) + Sparse MoE + GQA

Already included in the repo as [`models/tiny_hybrid_ssm.tkm`](https://github.com/BSODsystem32/Tokamak/blob/main/models/tiny_hybrid_ssm.tkm):

```bash
tkm.exe run models/tiny_hybrid_ssm.tkm --batch 16 --steps 50
```

Key ingredients inside:
- `Conv1D(c=128, k=4, groups=128, causal=true, bias=false)` — depthwise causal short-conv
- `GatedDeltaNet(heads=4, d=32)` — automatically uses the **Chunk-wise WY Parallel Tensor Core** engine for `Seq >= 32, d <= 128`
- `MoE(experts=4, top_k=2, interm=256, shared_interm=128, shared_gate=true, norm_topk=true)` — Sparse MoE with a gated shared expert

---

## Recipe 3: Diffusion / Rectified Flow-Matching (DiT or UNet)

Train a class-conditioned Rectified-Flow DiT or UNet directly from the prebuilt binary and dump a sample PNG grid:

```bash
tiny_diffusion_train.exe --arch dit  --steps 600 --sample-steps 25 --cfg 2.5 --out dit_samples.png
tiny_diffusion_train.exe --arch unet --steps 600 --sample-steps 25 --cfg 2.5 --out unet_samples.png
```

In `.tkm`, Diffusion models use `TimeEmbed(c)`, `AdaLN` / `GroupNorm`, `@<scope>` U-Net skip connections, and `MSELoss` (see [`models/tiny_dit_flow.tkm`](https://github.com/BSODsystem32/Tokamak/blob/main/models/tiny_dit_flow.tkm) and [`models/tiny_unet_diffusion.tkm`](https://github.com/BSODsystem32/Tokamak/blob/main/models/tiny_unet_diffusion.tkm)).

---

## Recipe 4: QLoRA Fine-Tuning & Alignment (`SFT`, `DPO`, `SimPO`, `GRPO`)

Fine-tune a real HuggingFace or GGUF model on a single consumer GPU (e.g., 6–8 GB VRAM) and export standard PEFT LoRA weights:

```bash
# QLoRA SFT (W4A16 trunk + W8A16 Embedding + chunked SoftmaxCE)
qlora_finetune.exe --model-dir ./Qwen3-0.6B --emb-quant w8a16 --seq 256 --steps 15 --out-dir ./qwen3_lora

# Single-base DPO, reference-free SimPO, or live online GRPO
align_finetune.exe --model ./Qwen3-0.6B --algo dpo   --steps 12 --lr 5e-4 --out ./dpo_out
align_finetune.exe --model ./Qwen3-0.6B --algo simpo --steps 12 --lr 5e-4 --beta 2.0 --gamma 0.5 --out ./simpo_out
align_finetune.exe --model ./Qwen3-0.6B --algo grpo  --data ./prompts.jsonl --group 4 --max-new 24 --out ./grpo_out

# Multimodal VLM SFT / DPO (with image input)
align_finetune.exe --model ./SmolVLM-256M-Instruct --image assets/logo.png --algo dpo --steps 8 --seq 192 --out ./vlm_dpo_lora
```

> **In `.tkm` files:** adding `quant: w4a16(group=128)` and `lora: r=16, alpha=32` at the top automatically freezes all base weights (`freeze_base = 1`, zero base gradients/optimizer states) and trains only the LoRA adapters.

---

## Common Training Flags (`tkm run`)
- `--batch <N>` — batch size (default `64`)
- `--steps <N>` — number of training steps (default `100`)
- `--lr <float>` — learning rate (default `1e-3`)
- `--train` / `--inference` — force mode (normally auto-detected from loss sink)
- `--save <w.bin>` / `--load <w.bin>` — native binary checkpoint I/O
- `--save-st <w.safetensors>` / `--load-st <w.safetensors>` — `.safetensors` weight I/O

Full reference: [docs/SPEC_DSL.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/SPEC_DSL.md) & [docs/CLI_GUIDE.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/CLI_GUIDE.md).
