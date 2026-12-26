🌐 [English](06-Troubleshooting-FAQ) | **繁體中文** | [日本語](06-Troubleshooting-FAQ-ja)

# 6. 疑難排解與 FAQ

把研究者最常踩到的坑，全部用人話一次講清楚。
> **提示：** 以下指令採跨平台寫法（`tkm`、`tkm_audit`）；Windows 環境對應為 `tkm.exe`、`tkm_audit.exe`。

---

## 1. 訓練 Loss 變成 `NaN` 或 `Inf` 怎麼辦？
- **優先改用 `dtype: bf16`**（只要你的顯卡是 RTX 30/40/50 系列或 A100/H100，即 `sm_80+`）。BF16 擁有跟 FP32 一樣的指數範圍（`±3.4e38`），幾乎不會溢位。
- **若必須用 FP16（`sm_75` 或量化訓練）：** 務必在優化器開動態 Loss Scaling 與梯度裁切：
  ```yaml
  optimizer: adamw(beta1=0.9, beta2=0.95, wd=0.01, grad_clip=1.0, loss_scale=dynamic)
  ```
- **用了自訂 `defop`？** 檢查公式裡有沒有 `exp(大數)`、`log(0)` 或除以 `0`。請加上 `min(x, 10.0)` 或 `+ 1e-6` 保護，並先在 `tkm studio` → **Formula Lab** 畫曲線驗證。
- **調低 `--lr`**（例如 Transformer 從 `1e-3` 降到 `3e-4`）並加上 `warmup=100`。

---

## 2. 顯存不足（OOM / `out of memory`）怎麼辦？
如果執行時出現 `cudaErrorMemoryAllocation` 或 `out of memory`：
- **先調小 `--batch`**（或 `--seq`），並改用梯度累積（`--grad-accum 4`）或在 `.tkm` 開啟 `checkpoint: true`。
- **LLM / VLM / Diffusion 推論：** 加上 `--quant w4a16 --kv-quant int8`（Diffusion 請加 `--tiled-vae --low-vram`）。
- **開練前先查精確 VRAM 佔用：** 執行 `tkm inspect model.tkm --batch 16 --emit-arena arena.json`。
- 完整省顯存對照表與加速設定，請直接參考 **[5. 顯存與速度速查表](05-VRAM-and-Speed-Cheat-Sheet-zh-TW)**。

---

## 3. 出現 `CUDA driver version is insufficient`（驅動版本過舊）
雖然預編譯包已經內附 CUDA 13.x Runtime 函式庫（`cudart` / `cublas` / `nvrtc`），**但本機的 NVIDIA 顯卡驅動程式仍須夠新，才能支援該版本的 CUDA Runtime**。
- 請先執行 `tkm doctor`（或 `tkm doctor --json`）一次診斷 GPU、驅動與 Runtime 版本、NVRTC 與快取狀態，或執行 `nvidia-smi` 查看右上角的 **`CUDA Version`**。
- 若版本低於預編譯包所對應的 CUDA 版本（例如本機驅動只支援 `12.x`，但執行了 CUDA `13.x` 預編譯檔），請**更新 NVIDIA 顯卡驅動程式**，或改用本機已安裝的 CUDA Toolkit 從原始碼編譯。
- 更新驅動後，建議執行一次 `tkm cache-clear` 清除舊的 NVRTC 快取。

---

## 4. FP16 跟 BF16 該怎麼選？
| 模式 | 硬體需求 | 最適合的情境 | 目前限制 |
| :--- | :--- | :--- | :--- |
| **`dtype: fp16`**（預設） | `sm_75+`（Turing 以上） | 所有功能——包含 `W4A16`/`W8A16`、`MoE_FFN`、KV-Cache 與 Paged KV | 動態範圍較小（`±65504`），訓練時務必開 `loss_scale=dynamic`。 |
| **`dtype: bf16`** | `sm_80+`（Ampere 以上） | 稠密 LLM / SSM / Diffusion / LoRA 訓練，幾乎零溢位煩惱 | 目前執行期會拒絕與 `W4A16`/`W8A16`、`MoE_FFN`、KV-Cache 或 Paged KV 混用。 |

---

## 5. 載入 `.tkm` 時出現 `[TKM Shape Error]`
Tokamak 會在啟動 GPU 前做嚴格形狀檢查，避免靜默記憶體毀損：
- **奇數通道數：** Plasma 算子、`MixPool` 與 `AvgPool` 使用 `half2` 向量化，通道數必須為**偶數**（如 `32, 64, 128`）。
- **量化對齊：** `W4A16` / `W8A16` 要求 `group % 8 == 0`、`in_dim % group == 0` 且 `in_dim % 8 == 0`。
- **不要重複加 `Softmax`：** `SoftmaxCE`、`SoftmaxFocal` 與 `SoftmaxMSE` 內部都已包含穩定的融合 Softmax，**請勿**在它們前面多接一個 `-> Softmax`。

---

## 6. 為什麼第一次跑會卡幾秒，第二次就秒開？
第一次執行時，Tokamak 會透過 **NVRTC** 把你的融合／自訂 Kernel 即時編成 GPU 機器碼（CUBIN）並存到本機快取；之後啟動會直接讀取快取。如果你更新了顯卡驅動或想清掉快取重編：
```bash
tkm cache-clear
```

---

## 7. 我怎麼確定模型或自訂公式的數學梯度是對的？
```bash
# 快速 GPU 數值微分驗證
tkm numcheck

# 完整雙層引擎 + FP64 數學稽核
tkm_audit --verbose

# 嚴格 IEEE-754 模式（關閉快速數學近似）
tkm_audit --strict-ieee
```

---

## 8. 常見快問快答
- **Q：真的完全不需要 Python 嗎？**
  A：真的！無論訓練、推論、`tkm studio` 還是 `tkm_serve`，全程零 Python。
- **Q：可以直接載入 PyTorch / HuggingFace 的權重嗎？**
  A：可以，原生支援單檔／多分片 `.safetensors` 與 `.gguf`（v2/v3）。
- **Q：可以在自己的 C/C++ 專案裡不引 CUDA 標頭檔直接嵌入 Tokamak 嗎？**
  A：可以！透過 `make install`（或解壓 Release 的 SDK 包）後，直接用 `pkg-config --cflags --libs tokamak` 或 CMake `find_package(Tokamak REQUIRED)`（`Tokamak::tokamak`）即可連結。範例見 [examples/sdk_minimal.c](https://github.com/BSODsystem32/Tokamak/blob/main/examples/sdk_minimal.c) 與 [docs/C_API.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/C_API.md)。
- **Q：發現 Bug 或想許願新算子要去哪？**
  A：歡迎到 [GitHub Issues](https://github.com/BSODsystem32/Tokamak/issues) 回報，或看 [CONTRIBUTING_OP.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/CONTRIBUTING_OP.md)，只要 5 行公式就能新增內建算子。
