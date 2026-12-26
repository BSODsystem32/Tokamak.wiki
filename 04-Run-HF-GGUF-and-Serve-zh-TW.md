🌐 [English](04-Run-HF-GGUF-and-Serve) | **繁體中文** | [日本語](04-Run-HF-GGUF-and-Serve-ja)

# 4. 零轉檔跑 HuggingFace / GGUF 與開 OpenAI 相容 API

Tokamak 用純 C 直接讀取 HuggingFace 資料夾（`config.json`、`tokenizer.json`、單檔或多分片 `.safetensors`）、AutoAWQ / AutoGPTQ 量化檔與單檔 `.gguf`——**免轉檔、免 Python**。

---

## 1. 和 LLM 聊天（`hf_llm_chat`）

```bash
# 跑 HuggingFace 資料夾（支援 Llama、Qwen2.5、Qwen3、SmolLM2、Gemma-2、Phi-3）
hf_llm_chat --model-dir ./Qwen2.5-0.5B-Instruct --prompt "用一句話解釋 CUDA Graph。" --max-tokens 200

# 省略 --prompt 即可進入互動多輪對話（指令：/reset, /think, /nothink, /quit）
hf_llm_chat --model-dir ./Qwen3-1.7B --quant w4a16 --kv-quant int8 --no-think

# 直接跑單檔 .gguf
hf_llm_chat --model ./Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --quant w4a16 --kv-quant int8 --prompt "解釋 C 語言指標。"

# 在量化底座上掛載 PEFT LoRA
hf_llm_chat --model-dir ./Qwen3-0.6B --quant w4a16 --emb-quant w8a16 --kv-quant int8 --lora ./qwen3_lora --no-think
```

### 進階加分：投機解碼與保證合法 JSON 輸出
```bash
# Draft-Target 投機解碼（例如用 0.6B 帶 1.7B 加速）
hf_llm_chat --model-dir ./Qwen3-1.7B --quant w4a16 --kv-quant int8 --draft-model ./Qwen3-0.6B --draft-quant w4a16 --spec-k 5 --no-think

# Byte-Trie JSON Schema 約束解碼（保證 100% 符合結構）
hf_llm_chat --model-dir ./Qwen3-1.7B --quant w4a16 --kv-quant int8 --no-think --temp 0 --json-schema ./schema.json --prompt "介紹 Tokamak。"
```

---

## 2. 多模態看圖（`hf_vlm_chat`）、語音轉文字（`hf_whisper_asr`）與生圖（`hf_diffusion`）

```bash
# 視覺語言模型 VLM（PNG、JPEG、BMP、PPM；支援 HF 或 GGUF + mmproj）
hf_vlm_chat --model ./SmolVLM-256M-Instruct --image ./scene.png --quant w4a16 --prompt "描述這張圖片。"

# OpenAI Whisper 語音轉文字（內建 GPU 加速 Log-Mel 前端！）
hf_whisper_asr --model ./whisper-tiny --audio ./jfk.wav --lang en --quant w8a16 --kv-quant int8

# Stable Diffusion 文生圖 / 圖生圖 / 局部重繪
hf_diffusion --model ./tiny-sd --prompt "a (glowing:1.3) tokamak plasma torus" --steps 20 --cfg 7.5 --scheduler dpm++ --size 1024x1024 --tiled-vae --low-vram --out out.png
```

---

## 3. 啟動 OpenAI 相容 API 伺服器（`tkm_serve`）

任何支援 OpenAI API 的前端或套件（Open WebUI、LangChain、`curl`、Python `openai` SDK）都能直接連上 `tkm_serve`：

```bash
# 多槽 LLM 伺服器（支援 LoRA 熱切換與 Prefix KV 快取）
tkm_serve --model-dir ./Qwen3-0.6B --quant w4a16 --kv-quant int8 --no-think --lora-named custom=./qwen3_lora --kv-slots 4 --port 8080

# 連續批次（Continuous Batching）+ Paged KV-Cache（CoW 前綴共享）
tkm_serve --model ./SmolLM2-135M-Instruct-Q8_0.gguf --quant w8a16 --group-size 32 --kv-quant int8 --paged-kv --max-batch 8 --kv-blocks 256 --port 18091

# VLM 視覺、Whisper 語音或 Diffusion 生圖伺服器
tkm_serve --model-dir ./SmolVLM-256M-Instruct --quant w4a16 --port 8080
tkm_serve --whisper ./whisper-tiny --port 18092
tkm_serve --diffusion ./tiny-sd --diffusion-tiled-vae --port 18093
```

### 用 `curl` 測試
```bash
# 對話補全
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen3","messages":[{"role":"user","content":"你好 Tokamak!"}],"max_tokens":64}'

# Whisper 語音轉錄
curl http://127.0.0.1:18092/v1/audio/transcriptions -F "file=@jfk.wav" -F "model=whisper-1"
```

支援端點：`/livez`、`/readyz`、`/health`、`/v1/models`、`/v1/chat/completions`（SSE 串流、tools、`json_schema`、Base64 圖片）、`/v1/embeddings`、`/v1/audio/transcriptions`、`/v1/images/generations`、`/v1/images/edits`。

### 正式環境部署（環境變數、Docker 與 systemd）
- **環境變數設定：** 支援 `TKM_MODEL_DIR`、`TKM_HOST`、`TKM_PORT`、`TKM_API_KEY`（CLI 旗標優先於環境變數；若綁定非 loopback 位址且未設 `TKM_API_KEY`，啟動時會輸出 `[WARNING]`）。
- **Kubernetes 探針：** `GET /livez` 與 `GET /readyz` 免 API Key 即可回應存活／就緒狀態（`GET /health` 亦會回報 `"version"`）。
- **容器與 systemd 範本：** 專案內建多階段 [deploy/Dockerfile](https://github.com/BSODsystem32/Tokamak/blob/main/deploy/Dockerfile) 與強化版 [deploy/tokamak-serve.service](https://github.com/BSODsystem32/Tokamak/blob/main/deploy/tokamak-serve.service)：
```bash
# 使用 Docker + NVIDIA Container Toolkit 建置並啟動
docker build -f deploy/Dockerfile -t tokamak-serve .
docker run --gpus all -p 8080:8080 -v /models:/models -e TKM_MODEL_DIR=/models/Qwen3-0.6B -e TKM_API_KEY=secret tokamak-serve
```

完整參數參考：[docs/CLI_GUIDE.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/CLI_GUIDE.md)。
