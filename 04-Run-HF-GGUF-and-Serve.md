🌐 **English** | [繁體中文](04-Run-HF-GGUF-and-Serve-zh-TW) | [日本語](04-Run-HF-GGUF-and-Serve-ja)

# 4. Run HuggingFace / GGUF Models & OpenAI-Compatible API Server

Tokamak loads HuggingFace directories (`config.json`, `tokenizer.json`, single or multi-shard `.safetensors`), AutoAWQ/AutoGPTQ checkpoints, and single-file `.gguf` models directly in pure C — **zero conversion scripts, zero Python**.

---

## 1. Chat with an LLM (`hf_llm_chat`)

```bash
# Run a HuggingFace folder (Llama, Qwen2.5, Qwen3, SmolLM2, Gemma-2, Phi-3)
hf_llm_chat --model-dir ./Qwen2.5-0.5B-Instruct --prompt "Explain CUDA Graphs briefly." --max-tokens 200

# Omit --prompt for interactive multi-turn chat (/reset, /think, /nothink, /quit)
hf_llm_chat --model-dir ./Qwen3-1.7B --quant w4a16 --kv-quant int8 --no-think

# Run a single-file .gguf directly
hf_llm_chat --model ./Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --quant w4a16 --kv-quant int8 --prompt "Explain C pointers."

# Load a PEFT LoRA adapter on top of a quantized base
hf_llm_chat --model-dir ./Qwen3-0.6B --quant w4a16 --emb-quant w8a16 --kv-quant int8 --lora ./qwen3_lora --no-think
```

### Bonus: Speculative Decoding & Guaranteed JSON Output
```bash
# Draft-target speculative decoding (e.g. 0.6B drafting for 1.7B)
hf_llm_chat --model-dir ./Qwen3-1.7B --quant w4a16 --kv-quant int8 --draft-model ./Qwen3-0.6B --draft-quant w4a16 --spec-k 5 --no-think

# Guaranteed schema-valid JSON output (Byte-Trie constrained decoding)
hf_llm_chat --model-dir ./Qwen3-1.7B --quant w4a16 --kv-quant int8 --no-think --temp 0 --json-schema ./schema.json --prompt "Describe Tokamak."
```

---

## 2. Multimodal Vision (`hf_vlm_chat`), Speech (`hf_whisper_asr`) & Images (`hf_diffusion`)

```bash
# Vision-Language Model (PNG, JPEG, BMP, PPM; HF or GGUF + mmproj)
hf_vlm_chat --model ./SmolVLM-256M-Instruct --image ./scene.png --quant w4a16 --prompt "Describe this image."

# OpenAI Whisper Speech-to-Text (GPU-accelerated Log-Mel frontend!)
hf_whisper_asr --model ./whisper-tiny --audio ./jfk.wav --lang en --quant w8a16 --kv-quant int8

# Stable Diffusion Text2Img / Img2Img / Inpainting
hf_diffusion --model ./tiny-sd --prompt "a (glowing:1.3) tokamak plasma torus" --steps 20 --cfg 7.5 --scheduler dpm++ --size 1024x1024 --tiled-vae --low-vram --out out.png
```

---

## 3. Start an OpenAI-Compatible API Server (`tkm_serve`)

Any tool that speaks the OpenAI API (Open WebUI, LangChain, `curl`, Python `openai` SDK) can connect to `tkm_serve`:

```bash
# Multi-slot LLM server with hot-swappable LoRA & prefix KV cache
tkm_serve --model-dir ./Qwen3-0.6B --quant w4a16 --kv-quant int8 --no-think --lora-named custom=./qwen3_lora --kv-slots 4 --port 8080

# Continuous batching with Paged KV-Cache (CoW prefix sharing)
tkm_serve --model ./SmolLM2-135M-Instruct-Q8_0.gguf --quant w8a16 --group-size 32 --kv-quant int8 --paged-kv --max-batch 8 --kv-blocks 256 --port 18091

# Vision, Whisper ASR, or Diffusion server
tkm_serve --model-dir ./SmolVLM-256M-Instruct --quant w4a16 --port 8080
tkm_serve --whisper ./whisper-tiny --port 18092
tkm_serve --diffusion ./tiny-sd --diffusion-tiled-vae --port 18093
```

### Quick `curl` Test
```bash
# Chat completion
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen3","messages":[{"role":"user","content":"Hello Tokamak!"}],"max_tokens":64}'

# Whisper audio transcription
curl http://127.0.0.1:18092/v1/audio/transcriptions -F "file=@jfk.wav" -F "model=whisper-1"
```

Supported endpoints: `/livez`, `/readyz`, `/health`, `/v1/models`, `/v1/chat/completions` (SSE streaming, tools, `json_schema`, Base64 vision), `/v1/embeddings`, `/v1/audio/transcriptions`, `/v1/images/generations`, `/v1/images/edits`.

### Production Deployment (Env Vars, Docker & systemd)
- **Environment variables:** `TKM_MODEL_DIR`, `TKM_HOST`, `TKM_PORT`, and `TKM_API_KEY` (CLI flags override env vars; binding a non-loopback address without `TKM_API_KEY` emits a startup `[WARNING]`).
- **Kubernetes probes:** `GET /livez` and `GET /readyz` bypass API-key auth so orchestrators can probe liveness/readiness cleanly (`GET /health` also reports `"version"`).
- **Container & systemd templates:** Ready-to-use multi-stage [deploy/Dockerfile](https://github.com/BSODsystem32/Tokamak/blob/main/deploy/Dockerfile) and hardened [deploy/tokamak-serve.service](https://github.com/BSODsystem32/Tokamak/blob/main/deploy/tokamak-serve.service) are included in the repository:
```bash
# Build & run with Docker + NVIDIA Container Toolkit
docker build -f deploy/Dockerfile -t tokamak-serve .
docker run --gpus all -p 8080:8080 -v /models:/models -e TKM_MODEL_DIR=/models/Qwen3-0.6B -e TKM_API_KEY=secret tokamak-serve
```

Full CLI reference: [docs/CLI_GUIDE.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/CLI_GUIDE.md).
