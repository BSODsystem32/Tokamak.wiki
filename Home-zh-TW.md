🌐 [English](Home) | **繁體中文** | [日本語](Home-ja)

# 歡迎來到 Tokamak Wiki

> **核心理念：** *科學家與研究者不該為了驗證一個新數學公式，被迫去跟 CUDA、CMake、PyTorch 版本衝突或指標對齊搏鬥。*

**Tokamak (`tkm`)** 是一套零依賴的純 C / CUDA 深度學習編譯器與執行引擎。你只需要寫下直覺的數學公式或簡短的 `.tkm` 模型藍圖，Tokamak 就會自動完成符號微分（求梯度）、NVRTC Kernel 融合、靜態 VRAM Arena 規劃與 CUDA Graph 捕獲。

---

## 你現在想做什麼？（點進去直接抄）

| 你的目標 | 直接看這頁 |
| :--- | :--- |
| **5 分鐘跑起來（免裝 Python、免編譯）** | [1. 5 分鐘快速上手](01-5-Minute-Quickstart-zh-TW) |
| **把論文裡的新激活函數 / Attention / SSM 公式直接編成 CUDA Kernel** | [2. 論文公式 → CUDA](02-Paper-Formula-to-CUDA-zh-TW) |
| **直接複製可跑的 `.tkm` 訓練範本（LLM、SSM、MoE、Diffusion、QLoRA、DPO/GRPO）** | [3. 訓練配方庫 (.tkm)](03-Training-Recipes-zh-TW) |
| **零轉檔跑 HuggingFace `.safetensors` / `.gguf`，或開 OpenAI 相容 API** | [4. 跑 HF / GGUF 與開 API](04-Run-HF-GGUF-and-Serve-zh-TW) |
| **顯存（VRAM）不夠用，或想把速度榨到極限** | [5. 顯存與速度速查表](05-VRAM-and-Speed-Cheat-Sheet-zh-TW) |
| **遇到 `NaN`、爆顯存、FP16/BF16 選擇或報錯怎麼辦** | [6. 疑難排解與 FAQ](06-Troubleshooting-FAQ-zh-TW) |

---

## Wiki 和 `docs/` 差在哪？

- **本 Wiki** 是「**抄作業實驗室**」：用最白話的方式提供可直接貼上執行的指令與範本。
- **儲存庫內的 `docs/`** 是「**精準工程規格書**」（隨每個版本同步鎖定）：
  - [SPEC_DSL.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/SPEC_DSL.md) — 完整 `.tkm` 語法與所有內建算子
  - [CLI_GUIDE.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/CLI_GUIDE.md) — `tkm`、`tkm_serve`、`hf_llm_chat`、`hf_vlm_chat`、`hf_whisper_asr`、`hf_diffusion` 完整參數
  - [C_API.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/C_API.md) — 將 `libtkm` / `tkm.dll` 嵌入 C/C++ 專案
  - [ARCHITECTURE.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/ARCHITECTURE.md) — 編譯器 Pass、FlashAttention-2 `mma.sync`、GDN Chunk-wise WY 與 Arena 內部設計
  - [BENCHMARKS.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/BENCHMARKS.md) — 可重現的硬體效能實測
