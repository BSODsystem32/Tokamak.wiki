🌐 [English](04-Run-HF-GGUF-and-Serve) | [繁體中文](04-Run-HF-GGUF-and-Serve-zh-TW) | **日本語**

# 4. HuggingFace / GGUF 推論と OpenAI 互換 API サーバ

Tokamak は HuggingFace ディレクトリ（`config.json`、`tokenizer.json`、単一／マルチシャード `.safetensors`）、AutoAWQ / AutoGPTQ、単一ファイル `.gguf` を純粋な C で直接読み込みます。**変換スクリプト不要・Python 不要**です。

---

## 1. LLM とチャットする（`hf_llm_chat`）

```bash
# HuggingFace フォルダを実行（Llama / Qwen2.5 / Qwen3 / SmolLM2 / Gemma-2 / Phi-3）
hf_llm_chat --model-dir ./Qwen2.5-0.5B-Instruct --prompt "CUDA Graph を一言で説明して。" --max-tokens 200

# --prompt を省略すると対話モード（コマンド：/reset, /think, /nothink, /quit）
hf_llm_chat --model-dir ./Qwen3-1.7B --quant w4a16 --kv-quant int8 --no-think

# 単一ファイル .gguf をそのまま実行
hf_llm_chat --model ./Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --quant w4a16 --kv-quant int8 --prompt "C言語のポインタを説明して。"

# 量子化ベースモデルに PEFT LoRA を適用
hf_llm_chat --model-dir ./Qwen3-0.6B --quant w4a16 --emb-quant w8a16 --kv-quant int8 --lora ./qwen3_lora --no-think
```

### 応用：投機的デコード＆スキーマ保証 JSON 出力
```bash
# Draft-Target 投機的デコード（0.6B で 1.7B を高速化）
hf_llm_chat --model-dir ./Qwen3-1.7B --quant w4a16 --kv-quant int8 --draft-model ./Qwen3-0.6B --draft-quant w4a16 --spec-k 5 --no-think

# Byte-Trie JSON Schema 制約デコード（100% 有効な JSON を保証）
hf_llm_chat --model-dir ./Qwen3-1.7B --quant w4a16 --kv-quant int8 --no-think --temp 0 --json-schema ./schema.json --prompt "Tokamak を紹介して。"
```

---

## 2. マルチモーダル画像（`hf_vlm_chat`）・音声文字起こし（`hf_whisper_asr`）・画像生成（`hf_diffusion`）

```bash
# Vision-Language Model（PNG / JPEG / BMP / PPM；HF または GGUF + mmproj）
hf_vlm_chat --model ./SmolVLM-256M-Instruct --image ./scene.png --quant w4a16 --prompt "この画像を説明して。"

# OpenAI Whisper 音声認識（GPU 高速化 Log-Mel フロントエンド内蔵！）
hf_whisper_asr --model ./whisper-tiny --audio ./jfk.wav --lang en --quant w8a16 --kv-quant int8

# Stable Diffusion Text2Img / Img2Img / Inpainting
hf_diffusion --model ./tiny-sd --prompt "a (glowing:1.3) tokamak plasma torus" --steps 20 --cfg 7.5 --scheduler dpm++ --size 1024x1024 --tiled-vae --low-vram --out out.png
```

---

## 3. OpenAI 互換 API サーバ起動（`tkm_serve`）

OpenAI API 対応ツール（Open WebUI、LangChain、`curl`、Python `openai` SDK など）からそのまま接続できます：

```bash
# マルチスロット LLM サーバ（LoRA ホットスワップ＆Prefix KV キャッシュ対応）
tkm_serve --model-dir ./Qwen3-0.6B --quant w4a16 --kv-quant int8 --no-think --lora-named custom=./qwen3_lora --kv-slots 4 --port 8080

# Continuous Batching + Paged KV-Cache（CoW プレフィックス共有）
tkm_serve --model ./SmolLM2-135M-Instruct-Q8_0.gguf --quant w8a16 --group-size 32 --kv-quant int8 --paged-kv --max-batch 8 --kv-blocks 256 --port 18091

# VLM・Whisper ASR・Diffusion サーバ
tkm_serve --model-dir ./SmolVLM-256M-Instruct --quant w4a16 --port 8080
tkm_serve --whisper ./whisper-tiny --port 18092
tkm_serve --diffusion ./tiny-sd --diffusion-tiled-vae --port 18093
```

### `curl` 動作確認
```bash
# チャット補完
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen3","messages":[{"role":"user","content":"こんにちは Tokamak!"}],"max_tokens":64}'

# Whisper 音声文字起こし
curl http://127.0.0.1:18092/v1/audio/transcriptions -F "file=@jfk.wav" -F "model=whisper-1"
```

対応エンドポイント：`/livez`、`/readyz`、`/health`、`/v1/models`、`/v1/chat/completions`（SSE ストリーミング、tools、`json_schema`、Base64 画像）、`/v1/embeddings`、`/v1/audio/transcriptions`、`/v1/images/generations`、`/v1/images/edits`。

### 本番デプロイ（環境変数・Docker・systemd）
- **環境変数：** `TKM_MODEL_DIR`、`TKM_HOST`、`TKM_PORT`、`TKM_API_KEY` に対応（CLI 引数が優先；非 loopback アドレスを `TKM_API_KEY` なしでバインドすると起動時に `[WARNING]` を出力）。
- **Kubernetes プローブ：** `GET /livez` と `GET /readyz` は API キー認証をバイパスして生存／準備状態を返します（`GET /health` には `"version"` も含まれます）。
- **コンテナ＆systemd テンプレート：** リポジトリにマルチステージ [deploy/Dockerfile](https://github.com/BSODsystem32/Tokamak/blob/main/deploy/Dockerfile) と強化済み [deploy/tokamak-serve.service](https://github.com/BSODsystem32/Tokamak/blob/main/deploy/tokamak-serve.service) を同梱しています：
```bash
# Docker + NVIDIA Container Toolkit でビルド＆起動
docker build -f deploy/Dockerfile -t tokamak-serve .
docker run --gpus all -p 8080:8080 -v /models:/models -e TKM_MODEL_DIR=/models/Qwen3-0.6B -e TKM_API_KEY=secret tokamak-serve
```

CLI リファレンス：[docs/CLI_GUIDE.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/CLI_GUIDE.md)。
