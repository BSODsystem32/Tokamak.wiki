🌐 [English](01-5-Minute-Quickstart) | [繁體中文](01-5-Minute-Quickstart-zh-TW) | **日本語**

# 1. 5分クイックスタート（Python 不要・ビルド不要）

Tokamak を使うのに Python、Conda、PyTorch、CMake は**一切不要**です。

## 動作環境
- **NVIDIA GPU**（Compute Capability `sm_75` Turing 以降；BF16 および `mma.sync` FlashAttention-2 を活かすには `sm_80+` Ampere / Ada / Blackwell 推奨）
- **NVIDIA ドライバ / CUDA Runtime**（Windows 10/11 または Linux x86_64）

---

## ステップ 1：ワンライナーでインストール（またはバイナリを手動取得）
SHA256 検証付きのビルド済みバイナリを 1 コマンドで導入できます：

```bash
# Linux (x86_64)
curl -fsSL https://raw.githubusercontent.com/BSODsystem32/Tokamak/main/scripts/install.sh | bash

# Windows (PowerShell x64)
irm https://raw.githubusercontent.com/BSODsystem32/Tokamak/main/scripts/install.ps1 | iex
```

または **[GitHub Releases](https://github.com/BSODsystem32/Tokamak/releases/latest)** からアーカイブを手動ダウンロードして展開します。

*（任意：ソースからビルド／Pure-C SDK をインストールする場合）*
- **Windows:** `build.bat core`（`tkm.exe` と `tkm_audit.exe` を生成）
- **Linux:** `make && sudo make install`（`tkm`、`libtkm`、`tkm.h`、`pkg-config` `tokamak.pc`、CMake `TokamakConfig.cmake` を導入）

---

## ステップ 2：1コマンドで GPU・環境を確認
まず `tkm doctor` で GPU・ドライバ互換性・NVRTC・キャッシュを診断し、続けて有限差分チェック（`numcheck`）と学習デモ（`demo`）を実行します：

```bash
tkm --version
tkm doctor          # --json を付けると CI / スクリプト向けに JSON 出力
tkm numcheck
tkm demo
```

*（Windows では `tkm.exe` / `tkm`、Linux のローカルビルド直下では `./tkm` を使用します。）*

`tkm doctor` が正常終了し、`demo` の loss が減少すれば GPU・NVRTC JIT・CUDA Graph はすべて準備完了です。

---

## ステップ 3：内蔵 Web Studio（`tkm studio`）を起動
最初から `.tkm` ファイルを手書きしたくない場合は、**外部依存ゼロの純 C 製 Web UI**（日本語 / 繁體中文 / English 対応）が使えます。ローカルだけでなくリモート GPU サーバの SSH トンネル経由でも快適に動作します：

```bash
# ローカル起動（ブラウザを自動で開く）
tkm studio --port 8080 --open

# リモート GPU サーバ（loopback バインド＋手元 PC から SSH 転送）
tkm studio --host 127.0.0.1 --port 8080
# 手元の PC で実行：ssh -N -L 8080:127.0.0.1:8080 user@gpu-server

# 任意：トークン認証を有効化（共有ノードでは環境変数を推奨）
TKM_STUDIO_TOKEN=your-secret tkm studio --host 0.0.0.0 --port 8080
```

**Tokamak Studio** でできること：
1. **ドラッグ＆ドロップ構築とファイル入出力**：ローカルの `.tkm` を開く／ドロップして双方向リアルタイム編集し、`.tkm`・生成 `.cu`・`arena.json` をワンクリックでエクスポート。
2. **Formula Lab（数式ラボ）**：`x * sigmoid(w * x)` などを入力すると、`f(x)`・`f'(x)`・`∂f/∂w` のグラフを即座に描画し、4次 Richardson 数値勾配チェックを実行。
3. **カーネル融合・VRAM・CLI コマンド確認**：`PlasmaGroup` 融合状態と静的 Arena マップを確認し、そのまま使える `tkm run` コマンドのコピーや GPU ベンチマークを実行。

---

## ステップ 4：リファレンスモデルをターミナルから実行
```bash
# 小型 Hybrid SSM + MoE + GQA モデルを 50 ステップ学習
tkm run models/tiny_hybrid_ssm.tkm --batch 16 --steps 50

# 自動生成された CUDA C++ コードと静的 VRAM アリーナ配置を確認
tkm inspect models/tiny_hybrid_ssm.tkm --batch 16 --emit generated.cu --emit-arena arena.json
```

**次へ：** 最新 arXiv 論文の数式をそのまま融合 GPU カーネルにしたい方は **[2. 論文の数式 → CUDA](02-Paper-Formula-to-CUDA-ja)** へどうぞ。
