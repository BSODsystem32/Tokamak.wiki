🌐 [English](Home) | [繁體中文](Home-zh-TW) | **日本語**

# Tokamak Wiki へようこそ

> **コンセプト：** *研究者や科学者が新しい数式アイデアを試すためだけに、CUDA・CMake・PyTorch の依存地獄やポインタ演算と戦う必要はありません。*

**Tokamak (`tkm`)** は、外部依存ゼロの純粋な C / CUDA 深層学習コンパイラ＆ランタイムです。数式や短い `.tkm` モデル設計図を書くだけで、記号自動微分（勾配導出）・NVRTC カーネル融合・静的 VRAM アリーナ設計・CUDA Graph キャプチャをすべて自動で行います。

---

## 今やりたいことは何ですか？（すぐコピペして実行）

| 目的 | ここからスタート |
| :--- | :--- |
| **5分で動かす（Python 不要・ビルド不要）** | [1. 5分クイックスタート](01-5-Minute-Quickstart-ja) |
| **論文の活性化関数・Attention・SSM の数式をそのまま CUDA カーネル化** | [2. 論文の数式 → CUDA](02-Paper-Formula-to-CUDA-ja) |
| **そのまま動く `.tkm` 学習テンプレート集（LLM / SSM / MoE / Diffusion / QLoRA / DPO・GRPO）** | [3. 学習レシピ集 (.tkm)](03-Training-Recipes-ja) |
| **HuggingFace `.safetensors` / `.gguf` を変換なしで実行・OpenAI 互換 API 起動** | [4. HF / GGUF 推論と API](04-Run-HF-GGUF-and-Serve-ja) |
| **VRAM 不足を解消したい・推論/学習を最速にしたい** | [5. VRAM・高速化チートシート](05-VRAM-and-Speed-Cheat-Sheet-ja) |
| **`NaN`・VRAM 不足・FP16 vs BF16・エラー対処法** | [6. トラブルシューティング](06-Troubleshooting-FAQ-ja) |

---

## Wiki と `docs/` の使い分け

- **この Wiki** は「**コピペ実用レシピ集**」：専門用語を最小限にし、そのまま動くコマンドと `.tkm` 例をまとめています。
- **リポジトリ内の `docs/`** は「**厳密な技術リファレンス**」（各リリースと完全同期）：
  - [SPEC_DSL.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/SPEC_DSL.md) — `.tkm` 言語仕様と全組み込み演算子
  - [CLI_GUIDE.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/CLI_GUIDE.md) — `tkm`、`tkm_serve`、`hf_llm_chat`、`hf_vlm_chat`、`hf_whisper_asr`、`hf_diffusion` の全オプション
  - [C_API.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/C_API.md) — C/C++ アプリへの `libtkm` / `tkm.dll` 組み込み
  - [ARCHITECTURE.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/ARCHITECTURE.md) — コンパイラ最適化、FlashAttention-2 `mma.sync`、GDN Chunk-wise WY、Arena 設計
  - [BENCHMARKS.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/BENCHMARKS.md) — 再現可能なハードウェア計測結果
