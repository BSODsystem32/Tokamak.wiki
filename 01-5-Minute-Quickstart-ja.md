🌐 [English](01-5-Minute-Quickstart) | [繁體中文](01-5-Minute-Quickstart-zh-TW) | **日本語**

# 1. 5分クイックスタート（Python 不要・ビルド不要）

Tokamak を使うのに Python、Conda、PyTorch、CMake は**一切不要**です。

## 動作環境
- **NVIDIA GPU**（Compute Capability `sm_75` Turing 以降；BF16 および `mma.sync` FlashAttention-2 を活かすには `sm_80+` Ampere / Ada / Blackwell 推奨）
- **NVIDIA ドライバ / CUDA Runtime**（Windows 10/11 または Linux x86_64）

---

## ステップ 1：バイナリをダウンロード
**[GitHub Releases](https://github.com/BSODsystem32/Tokamak/releases)** からお使いの OS 向けアーカイブをダウンロードして展開するだけです。

*（任意：ソースから自分でビルドしたい場合のみ）*
- **Windows:** `build.bat core`（`tkm.exe` と `tkm_audit.exe` を生成）
- **Linux:** `make`

---

## ステップ 2：1コマンドで GPU 動作確認
組み込みの有限差分微分チェック（`numcheck`）と合成データ学習デモ（`demo`）を実行します：

```bash
# Windows
tkm.exe numcheck
tkm.exe demo

# Linux
./tkm numcheck
./tkm demo
```

`PASS` と表示され、loss が減少すれば GPU・NVRTC JIT・CUDA Graph はすべて正常に動作しています。

---

## ステップ 3：内蔵 Web Studio（`tkm studio`）を起動
最初から `.tkm` ファイルを手書きしたくない場合は、**外部依存ゼロの純 C 製 Web UI**（日本語 / 繁體中文 / English 対応）が使えます：

```bash
# Windows
tkm.exe studio --port 8080 --open

# Linux（ローカルまたは SSH トンネル経由）
./tkm studio --host 127.0.0.1 --port 8080
```

**Tokamak Studio** でできること：
1. **ドラッグ＆ドロップでモデル構築**：ビジュアルノードと `.tkm` テキストが双方向にリアルタイム同期。
2. **Formula Lab（数式ラボ）**：`x * sigmoid(w * x)` などを入力すると、$f(x)$・$f'(x)$・$\partial f/\partial w$ のグラフを即座に描画し、4次 Richardson 数値勾配チェックを実行。
3. **カーネル融合と VRAM の可視化**：`PlasmaGroup` 融合状態を確認し、ブラウザ上からそのまま GPU ベンチマークを実行。

---

## ステップ 4：リファレンスモデルをターミナルから実行
```bash
# 小型 Hybrid SSM + MoE + GQA モデルを 50 ステップ学習
tkm.exe run models/tiny_hybrid_ssm.tkm --batch 16 --steps 50

# 自動生成された CUDA C++ コードと静的 VRAM アリーナ配置を確認
tkm.exe inspect models/tiny_hybrid_ssm.tkm --batch 16 --emit generated.cu --emit-arena arena.json
```

**次へ：** 最新 arXiv 論文の数式をそのまま融合 GPU カーネルにしたい方は **[2. 論文の数式 → CUDA](02-Paper-Formula-to-CUDA-ja)** へどうぞ。
