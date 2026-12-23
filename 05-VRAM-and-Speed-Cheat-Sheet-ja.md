🌐 [English](05-VRAM-and-Speed-Cheat-Sheet) | [繁體中文](05-VRAM-and-Speed-Cheat-Sheet-zh-TW) | **日本語**

# 5. VRAM 節約・高速化チートシート

VRAM が足りない、あるいは `tok/s` や学習速度をさらに伸ばしたいときの早見表です。**C/CUDA の書き換えは一切不要**です。

---

## 学習時に VRAM が足りないとき

| テクニック | 設定方法 | 効果 |
| :--- | :--- | :--- |
| **Gradient Checkpointing** | `.tkm` に `checkpoint: true`（または `layer x 6 checkpoint: { ... }`） | 逆伝播時に CUDA Graph 内で活性化を再計算し、VRAM を大幅削減。 |
| **チャンク化 SoftmaxCE** | `FC(vocab, tie=emb) -> SoftmaxCE(chunk=256)` | 巨大な `[B*Seq, Vocab]` logits を VRAM に展開しない（128K+ 語彙で効果絶大）。 |
| **勾配累積** | `optimizer: adamw(..., accum_steps=4)` | マイクロバッチの VRAM を抑えつつ実質バッチサイズを維持。 |
| **QLoRA（`W4A16` + LoRA）** | `quant: w4a16(group=128)` + `lora: r=16, alpha=32` | 凍結ベース重みを 4-bit 圧縮し、ベース勾配・オプティマイザ状態をゼロ化。 |
| **アリーナ事前確認** | `tkm.exe inspect model.tkm --batch 16 --emit-arena arena.json` | 学習開始前に静的 VRAM 総量とピーク消費量を正確に表示。 |

---

## 推論時に VRAM が足りないとき

| テクニック | フラグ / 設定 | 効果 |
| :--- | :--- | :--- |
| **4-bit / 8-bit 重み量子化** | `--quant w4a16` / `--quant w8a16`（＋ `--emb-quant w8a16`） | 重み VRAM を約 3〜4 倍削減（融合 PTX `lop3` 逆量子化）。 |
| **量子化 KV-Cache** | `--kv-quant int8` / `--kv-quant int4` | 長文脈 KV-Cache を 1/2〜1/4 に圧縮（Warp Split-KV デコード）。 |
| **Paged KV-Cache** | `--paged-kv --max-batch 8 --kv-blocks 256`（`tkm_serve`） | KV の断片化を防ぎ、Copy-on-Write でシステムプロンプトを共有。 |
| **MoE ホストオフロード** | `--moe-offload`（または `.tkm` で `offload=host`） | Pinned RAM から 2 ストリーム・ダブルバッファでエキスパートを動的転送。 |
| **Diffusion 省 VRAM** | `--tiled-vae --low-vram`（`hf_diffusion`） | 6 GB GPU でも Tiled VAE で 1024×1024 以上の画像を生成可能。 |

---

## 速度を最大限に引き出す 4 つのコツ

1. **次元数は 2 のべき乗・16 の倍数にする：**
   - `sm_80+` GPU では `head_dim ∈ {64, 128}` で FlashAttention-2 `mma.sync` 64×64 最速パスが有効化されます（その他は WMMA フォールバック）。
   - `W4A16` / `W8A16` の最速 GEMV パスは `in_dim % 32 == 0`（かつ `group % 8 == 0`、`in_dim % group == 0`）が必要です。
   - `GatedDeltaNet` の Chunk-wise WY Tensor Core パスは `Seq >= 32` かつ `d <= 128` で自動有効化されます。
2. **計測時はブラウザなど GPU 使用アプリを閉じる：** Windows WDDM 環境では Chrome / Edge のハードウェアアクセラレーションが SM と DRAM 帯域を奪います。
3. **組み込みベンチマークを実行する：**
   ```bash
   tkm.exe bench       # クイックベンチマーク
   tkm.exe bench-all   # 全リファレンスモデル一括計測
   ```
4. **計算律速か帯域律速かを見極める：**
   - **LLM 単一デコード（`batch=1`）** はほぼ **VRAM 帯域律速** → `--quant w4a16 --kv-quant int8` や `--draft-model` 投機的デコードが最も効きます。
   - **LLM プリフィル＆学習** は **Tensor Core 計算律速** → `Seq` / `batch` を十分に取り、`sm_80+` の密モデル学習では `dtype: bf16` を選びましょう。

公式計測値：[docs/BENCHMARKS.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/BENCHMARKS.md)。
