🌐 [English](06-Troubleshooting-FAQ) | [繁體中文](06-Troubleshooting-FAQ-zh-TW) | **日本語**

# 6. トラブルシューティング＆FAQ

研究者がよくつまずくポイントを分かりやすくまとめました。
> **注：** 以下のコマンド例はクロスプラットフォーム表記（`tkm`、`tkm_audit`）を使用しています。Windows では `tkm.exe`、`tkm_audit.exe` として実行できます。

---

## 1. 学習 Loss が `NaN` や `Inf` になる
- **`dtype: bf16` に切り替える**（RTX 30/40/50 シリーズや A100/H100 などの `sm_80+` GPU）。BF16 は FP32 と同じ指数部レンジ（`±3.4e38`）を持ち、オーバーフローが極めて起きにくいです。
- **FP16 を使う場合（`sm_75` や量子化学習）：** 動的 Loss Scaling と勾配クリッピングを必ず有効にしてください：
  ```yaml
  optimizer: adamw(beta1=0.9, beta2=0.95, wd=0.01, grad_clip=1.0, loss_scale=dynamic)
  ```
- **カスタム `defop` を使っている場合：** `exp(大きな値)`、`log(0)`、`0` 除算がないか確認してください。`min(x, 10.0)` や `+ 1e-6` でガードし、先に `tkm studio` → **Formula Lab** でグラフを確認するのがおすすめです。
- **`--lr` を下げる**（Transformer なら `1e-3` → `3e-4` など）＋ `warmup=100` を追加します。

---

## 2. メモリ不足（OOM / `out of memory`）が出る
実行時に `cudaErrorMemoryAllocation` や `out of memory` が発生した場合：
- **`--batch`（または `--seq`）を減らし**、勾配累積（`--grad-accum 4`）や `.tkm` 内の `checkpoint: true` を有効にしてください。
- **LLM / VLM / Diffusion 推論：** `--quant w4a16 --kv-quant int8`（Diffusion は `--tiled-vae --low-vram`）を付けて実行します。
- **学習前に静的 VRAM 使用量を確認：** `tkm inspect model.tkm --batch 16 --emit-arena arena.json` で事前に消費量を確認できます。
- 詳しい省メモリ設定とチートシートは **[5. VRAM＆速度チートシート](05-VRAM-and-Speed-Cheat-Sheet-ja)** を参照してください。

---

## 3. `CUDA driver version is insufficient`（GPU ドライバが古い）
ビルド済みバイナリには CUDA 13.x Runtime ライブラリ（`cudart` / `cublas` / `nvrtc`）が同梱されていますが、**実行環境の NVIDIA GPU ドライバ自体がその CUDA バージョンに対応している必要があります**。
- まず `tkm doctor`（または `tkm doctor --json`）を実行すると GPU・ドライバ／ランタイム互換性・NVRTC・キャッシュ状態を一括診断できます。または `nvidia-smi` 右上の **`CUDA Version`** を確認してください。
- 同梱ランタイムより古い場合（例：CUDA `13.x` バイナリに対してドライバの上限が `12.x`）は、**NVIDIA ドライバを最新版に更新**するか、ローカルの CUDA Toolkit でソースからビルドしてください。
- ドライバ更新後は、念のため `tkm cache-clear` で NVRTC キャッシュをクリアすることをおすすめします。

---

## 4. FP16 と BF16 はどちらを選ぶべき？
| モード | 対応 GPU | おすすめ用途 | 現在の制限 |
| :--- | :--- | :--- | :--- |
| **`dtype: fp16`**（既定） | `sm_75+`（Turing 以降） | 全機能対応（`W4A16`/`W8A16`、`MoE_FFN`、KV-Cache、Paged KV を含む） | 表現範囲が狭め（`±65504`）。学習時は `loss_scale=dynamic` 推奨。 |
| **`dtype: bf16`** | `sm_80+`（Ampere 以降） | 密な LLM / SSM / Diffusion / LoRA 学習（オーバーフロー対策に最適） | 現時点では `W4A16`/`W8A16`、`MoE_FFN`、KV-Cache、Paged KV との併用は実行時エラーになります。 |

---

## 5. `.tkm` 読み込み時に `[TKM Shape Error]` が出る
Tokamak は GPU 実行前にテンソル形状を厳格に検証し、サイレントなメモリ破壊を防ぎます：
- **チャネル数が奇数：** Plasma 演算子・`MixPool`・`AvgPool` は `half2` ベクトル化を使うため、**偶数チャネル**（例：`32, 64, 128`）が必要です。
- **量子化アライメント：** `W4A16` / `W8A16` は `group % 8 == 0`、`in_dim % group == 0`、`in_dim % 8 == 0` が必要です。
- **`Softmax` の二重適用に注意：** `SoftmaxCE`・`SoftmaxFocal`・`SoftmaxMSE` は内部に融合 Softmax を含んでいます。直前に `-> Softmax` を置かないでください。

---

## 6. 初回実行だけ数秒かかり、2 回目から一瞬なのはなぜ？
初回実行時に **NVRTC** がカスタム／融合カーネルを GPU バイナリ（CUBIN）へ JIT コンパイルし、ローカルキャッシュに保存するためです。GPU ドライバ更新後などにキャッシュを消したい場合：
```bash
tkm cache-clear
```

---

## 7. モデルや自作数式の勾配が数学的に正しいか確認するには？
```bash
# GPU 有限差分チェック
tkm numcheck

# エンジン＆FP64 数学のフル監査
tkm_audit --verbose

# 厳格 IEEE-754 モード
tkm_audit --strict-ieee
```

---

## 8. よくある質問（FAQ）
- **Q：本当に Python は一切不要ですか？**
  A：はい！学習、推論、`tkm studio`、`tkm_serve` すべて Python ゼロで動きます。
- **Q：PyTorch / HuggingFace の重みを読み込めますか？**
  A：はい。単一／マルチシャード `.safetensors` と `.gguf`（v2/v3）にネイティブ対応しています。
- **Q：CUDA ヘッダなしで自分の C/C++ プロジェクトに組み込めますか？**
  A：はい。`make install`（または Release の SDK アーカイブ）から `pkg-config --cflags --libs tokamak` または CMake `find_package(Tokamak REQUIRED)`（`Tokamak::tokamak`）でリンクできます。[examples/sdk_minimal.c](https://github.com/BSODsystem32/Tokamak/blob/main/examples/sdk_minimal.c) と [docs/C_API.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/C_API.md) を参照してください。
- **Q：バグ報告や新しい演算子のリクエストはどこへ？**
  A：[GitHub Issues](https://github.com/BSODsystem32/Tokamak/issues) までどうぞ。数式だけの組み込み演算子なら [CONTRIBUTING_OP.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/CONTRIBUTING_OP.md) の手順で 5 行で追加できます。
