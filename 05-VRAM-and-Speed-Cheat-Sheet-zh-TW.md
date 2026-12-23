🌐 [English](05-VRAM-and-Speed-Cheat-Sheet) | **繁體中文** | [日本語](05-VRAM-and-Speed-Cheat-Sheet-ja)

# 5. 顯存（VRAM）與速度速查表

顯存爆了？想把 `tok/s` 或訓練步速再往上榨？直接照表開關對應參數即可——**完全不用改 C/CUDA 程式碼**。

---

## 訓練時顯存不夠用？

| 招式 | 怎麼開 | 效果 |
| :--- | :--- | :--- |
| **Gradient Checkpointing** | 在 `.tkm` 加 `checkpoint: true`（或 `layer x 6 checkpoint: { ... }`） | 反向傳播時於 CUDA Graph 內重算激活值，大幅砍掉激活顯存。 |
| **分塊 SoftmaxCE** | `FC(vocab, tie=emb) -> SoftmaxCE(chunk=256)` | 不必在顯存展開整張 `[B*Seq, Vocab]` logits（128K+ 詞表超有感）。 |
| **梯度累積** | `optimizer: adamw(..., accum_steps=4)` | 縮小單次 micro-batch 顯存，同時維持大等效 batch size。 |
| **QLoRA（`W4A16` + LoRA）** | `quant: w4a16(group=128)` + `lora: r=16, alpha=32` | 凍結底座壓縮為 4-bit，底座零梯度、零優化器狀態。 |
| **先看記憶體地圖** | `tkm.exe inspect model.tkm --batch 16 --emit-arena arena.json` | 還沒開練就能精準看到靜態 Arena 大小與生命週期峰值。 |

---

## 推論時顯存不夠用？

| 招式 | 參數 / 寫法 | 效果 |
| :--- | :--- | :--- |
| **4-bit / 8-bit 權重量化** | `--quant w4a16` 或 `--quant w8a16`（搭配 `--emb-quant w8a16`） | 權重顯存縮小約 3–4 倍，走融合 PTX `lop3` 反量化。 |
| **量化 KV-Cache** | `--kv-quant int8` 或 `--kv-quant int4` | 長上下文 KV-Cache 砍半到 1/4（走 Warp Split-KV 解碼）。 |
| **Paged KV-Cache** | `--paged-kv --max-batch 8 --kv-blocks 256`（`tkm_serve`） | 消除 KV 碎片並用 Copy-on-Write 共享系統提示詞前綴。 |
| **MoE 主記憶體卸載** | `--moe-offload`（或 `.tkm` 寫 `offload=host`） | 用雙串流 double-buffer 從 Pinned RAM 動態串流未啟用的專家權重。 |
| **Diffusion 低顯存模式** | `--tiled-vae --low-vram`（`hf_diffusion`） | 6 GB 顯卡也能用 Tiled VAE 解碼 1024×1024 以上大圖。 |

---

## 把速度榨乾的 4 個黃金法則

1. **維度盡量選 2 的次方或 16 的倍數：**
   - `sm_80+` GPU 上，FlashAttention-2 `mma.sync` 64×64 極速路徑支援 `head_dim ∈ {64, 128}`（其餘走 WMMA fallback）。
   - `W4A16` / `W8A16` 極速 GEMV 路徑要求 `in_dim % 32 == 0`（且 `group % 8 == 0`、`in_dim % group == 0`）。
   - `GatedDeltaNet` 的 Chunk-wise WY Tensor Core 路徑會在 `Seq >= 32` 且 `d <= 128` 時自動啟用。
2. **測速時關掉瀏覽器與吃顯卡的程式：** 在 Windows WDDM 下，Chrome / Edge 的硬體加速會搶 SM 與 DRAM 頻寬，測 `bench` 前先關掉最準。
3. **跑內建基準測試：**
   ```bash
   tkm.exe bench       # 快速參考模型測速
   tkm.exe bench-all   # 完整參考模型測速套件
   ```
4. **先搞清楚卡在算力還是頻寬：**
   - **LLM 單人解碼（`batch=1`）** 幾乎 100% 卡 **VRAM 頻寬**——開 `--quant w4a16 --kv-quant int8`（或 `--draft-model` 投機解碼）最有感。
   - **LLM Prefill 與訓練** 主要卡 **Tensor Core 算力**——拉高 `Seq` / `batch` 餵飽 SM，且在 `sm_80+` 稠密訓練時優先用 `dtype: bf16`。

官方實測數據請見 [docs/BENCHMARKS.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/BENCHMARKS.md)。
