🌐 [English](03-Training-Recipes) | **繁體中文** | [日本語](03-Training-Recipes-ja)

# 3. 可直接抄的訓練配方庫

挑一個最接近你實驗的架構，存成 `.tkm` 檔，然後執行 `tkm.exe run <檔名.tkm> --batch 16 --steps 100` 就能跑。

---

## 配方 1：現代 Llama / Qwen 風格 Transformer（BF16 + AdamW + Cosine LR）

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

## 配方 2：Hybrid SSM（`GatedDeltaNet`）+ Sparse MoE + GQA

儲存庫已內建完整範例 [`models/tiny_hybrid_ssm.tkm`](https://github.com/BSODsystem32/Tokamak/blob/main/models/tiny_hybrid_ssm.tkm)：

```bash
tkm.exe run models/tiny_hybrid_ssm.tkm --batch 16 --steps 50
```

裡面的核心組件：
- `Conv1D(c=128, k=4, groups=128, causal=true, bias=false)` — 因果深度卷積（short-conv）
- `GatedDeltaNet(heads=4, d=32)` — 只要 `Seq >= 32, d <= 128` 就會自動走 **Chunk-wise WY 平行 Tensor Core** 引擎
- `MoE(experts=4, top_k=2, interm=256, shared_interm=128, shared_gate=true, norm_topk=true)` — 含門控共享專家的 Sparse MoE

---

## 配方 3：Diffusion / Rectified Flow-Matching（DiT 或 UNet）

用內建執行檔直接訓練條件式 Rectified-Flow DiT / UNet 並輸出取樣圖：

```bash
tiny_diffusion_train.exe --arch dit  --steps 600 --sample-steps 25 --cfg 2.5 --out dit_samples.png
tiny_diffusion_train.exe --arch unet --steps 600 --sample-steps 25 --cfg 2.5 --out unet_samples.png
```

在 `.tkm` 裡，擴散模型使用 `TimeEmbed(c)`、`AdaLN` / `GroupNorm`、`@<scope>` U-Net 跨層跳接與 `MSELoss`（參考 [`models/tiny_dit_flow.tkm`](https://github.com/BSODsystem32/Tokamak/blob/main/models/tiny_dit_flow.tkm) 與 [`models/tiny_unet_diffusion.tkm`](https://github.com/BSODsystem32/Tokamak/blob/main/models/tiny_unet_diffusion.tkm)）。

---

## 配方 4：QLoRA 微調與對齊訓練（`SFT`、`DPO`、`SimPO`、`GRPO`）

在單張消費級顯卡（例如 6–8 GB VRAM）上微調真實的 HuggingFace 或 GGUF 模型，並匯出標準 PEFT LoRA 權重：

```bash
# QLoRA SFT（W4A16 主幹 + W8A16 Embedding + 分塊 SoftmaxCE）
qlora_finetune.exe --model-dir ./Qwen3-0.6B --emb-quant w8a16 --seq 256 --steps 15 --out-dir ./qwen3_lora

# 單底座 DPO、免參考模型 SimPO、或線上即時取樣 GRPO
align_finetune.exe --model ./Qwen3-0.6B --algo dpo   --steps 12 --lr 5e-4 --out ./dpo_out
align_finetune.exe --model ./Qwen3-0.6B --algo simpo --steps 12 --lr 5e-4 --beta 2.0 --gamma 0.5 --out ./simpo_out
align_finetune.exe --model ./Qwen3-0.6B --algo grpo  --data ./prompts.jsonl --group 4 --max-new 24 --out ./grpo_out

# 多模態 VLM SFT / DPO（帶圖片輸入）
align_finetune.exe --model ./SmolVLM-256M-Instruct --image assets/logo.png --algo dpo --steps 8 --seq 192 --out ./vlm_dpo_lora
```

> **在 `.tkm` 裡：** 只要頂部加上 `quant: w4a16(group=128)` 與 `lora: r=16, alpha=32`，引擎會自動凍結底座權重（`freeze_base = 1`，底座零梯度與零優化器顯存）並只訓練 LoRA adapter。

---

## `tkm run` 常用參數
- `--batch <N>` — 批次大小（預設 `64`）
- `--steps <N>` — 訓練步數（預設 `100`）
- `--lr <float>` — 學習率（預設 `1e-3`）
- `--train` / `--inference` — 強制指定模式（通常依 loss 結尾自動偵測）
- `--save <w.bin>` / `--load <w.bin>` — 原生二進位權重存讀
- `--save-st <w.safetensors>` / `--load-st <w.safetensors>` — `.safetensors` 權重存讀

完整參考：[docs/SPEC_DSL.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/SPEC_DSL.md) 與 [docs/CLI_GUIDE.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/CLI_GUIDE.md)。
