🌐 [English](03-Training-Recipes) | [繁體中文](03-Training-Recipes-zh-TW) | **日本語**

# 3. コピペで動く学習レシピ集

実験に近いアーキテクチャを選んで `.tkm` ファイルに保存し、`tkm.exe run <file.tkm> --batch 16 --steps 100` でそのまま学習できます。

---

## レシピ 1：モダン Llama / Qwen 風 Transformer（BF16 + AdamW + Cosine LR）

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

## レシピ 2：Hybrid SSM（`GatedDeltaNet`）+ Sparse MoE + GQA

リポジトリ内の [`models/tiny_hybrid_ssm.tkm`](https://github.com/BSODsystem32/Tokamak/blob/main/models/tiny_hybrid_ssm.tkm) をそのまま実行できます：

```bash
tkm.exe run models/tiny_hybrid_ssm.tkm --batch 16 --steps 50
```

主な構成要素：
- `Conv1D(c=128, k=4, groups=128, causal=true, bias=false)` — 因果 Depthwise Short-Conv
- `GatedDeltaNet(heads=4, d=32)` — `Seq >= 32, d <= 128` で **Chunk-wise WY 並列 Tensor Core** エンジンが自動有効化
- `MoE(experts=4, top_k=2, interm=256, shared_interm=128, shared_gate=true, norm_topk=true)` — ゲート付き共有エキスパートを備える Sparse MoE

---

## レシピ 3：Diffusion / Rectified Flow-Matching（DiT または UNet）

ビルド済みバイナリでクラス条件付き Rectified-Flow DiT / UNet を学習し、サンプル画像グリッドを PNG 出力します：

```bash
tiny_diffusion_train.exe --arch dit  --steps 600 --sample-steps 25 --cfg 2.5 --out dit_samples.png
tiny_diffusion_train.exe --arch unet --steps 600 --sample-steps 25 --cfg 2.5 --out unet_samples.png
```

`.tkm` では `TimeEmbed(c)`、`AdaLN` / `GroupNorm`、`@<scope>` U-Net スキップ接続、`MSELoss` を使用します（[`models/tiny_dit_flow.tkm`](https://github.com/BSODsystem32/Tokamak/blob/main/models/tiny_dit_flow.tkm) および [`models/tiny_unet_diffusion.tkm`](https://github.com/BSODsystem32/Tokamak/blob/main/models/tiny_unet_diffusion.tkm) を参照）。

---

## レシピ 4：QLoRA ファインチューニング＆アライメント（`SFT` / `DPO` / `SimPO` / `GRPO`）

コンシューマー向け GPU 1 枚（6〜8 GB VRAM 程度）で実モデルの HuggingFace / GGUF を微調整し、標準 PEFT LoRA を出力します：

```bash
# QLoRA SFT（W4A16 ベース + W8A16 Embedding + チャンク化 SoftmaxCE）
qlora_finetune.exe --model-dir ./Qwen3-0.6B --emb-quant w8a16 --seq 256 --steps 15 --out-dir ./qwen3_lora

# 単一ベース DPO、リファレンス不要 SimPO、オンラインサンプリング GRPO
align_finetune.exe --model ./Qwen3-0.6B --algo dpo   --steps 12 --lr 5e-4 --out ./dpo_out
align_finetune.exe --model ./Qwen3-0.6B --algo simpo --steps 12 --lr 5e-4 --beta 2.0 --gamma 0.5 --out ./simpo_out
align_finetune.exe --model ./Qwen3-0.6B --algo grpo  --data ./prompts.jsonl --group 4 --max-new 24 --out ./grpo_out

# マルチモーダル VLM の SFT / DPO（画像入力対応）
align_finetune.exe --model ./SmolVLM-256M-Instruct --image assets/logo.png --algo dpo --steps 8 --seq 192 --out ./vlm_dpo_lora
```

> **`.tkm` での指定：** 先頭に `quant: w4a16(group=128)` と `lora: r=16, alpha=32` を書くだけでベース重みが自動凍結され（`freeze_base = 1`、ベース勾配・オプティマイザ状態ゼロ）、LoRA アダプタのみが学習されます。

---

## `tkm run` よく使うオプション
- `--batch <N>` — バッチサイズ（デフォルト `64`）
- `--steps <N>` — 学習ステップ数（デフォルト `100`）
- `--lr <float>` — 学習率（デフォルト `1e-3`）
- `--train` / `--inference` — モード強制指定（通常は loss ノードから自動判別）
- `--save <w.bin>` / `--load <w.bin>` — ネイティブバイナリ重み保存・読込
- `--save-st <w.safetensors>` / `--load-st <w.safetensors>` — `.safetensors` 重み保存・読込

詳細リファレンス：[docs/SPEC_DSL.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/SPEC_DSL.md) / [docs/CLI_GUIDE.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/CLI_GUIDE.md)。
