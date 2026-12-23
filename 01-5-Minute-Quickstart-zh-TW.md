🌐 [English](01-5-Minute-Quickstart) | **繁體中文** | [日本語](01-5-Minute-Quickstart-ja)

# 1. 5 分鐘快速上手（免 Python、免編譯）

使用 Tokamak **不需要**安裝 Python、Conda、PyTorch 或 CMake。

## 事前準備
- 一張 **NVIDIA GPU**（架構 `sm_75` Turing 以上；建議 `sm_80+` Ampere / Ada / Blackwell 以啟用 BF16 與 `mma.sync` FlashAttention-2）。
- 已安裝 **NVIDIA 驅動程式 / CUDA Runtime**（Windows 10/11 或 Linux x86_64）。

---

## 第一步：下載執行檔
直接到 **[GitHub Releases](https://github.com/BSODsystem32/Tokamak/releases)** 下載對應作業系統的壓縮檔並解壓即可。

*（選用——僅在你想從原始碼編譯時需要）*：
- **Windows：** `build.bat core`（產出 `tkm.exe` 與 `tkm_audit.exe`）
- **Linux：** `make`

---

## 第二步：一行指令確認 GPU 正常運作
執行內建的數值微分驗證（`numcheck`）與快速合成訓練範例（`demo`）：

```bash
# Windows
tkm.exe numcheck
tkm.exe demo

# Linux
./tkm numcheck
./tkm demo
```

只要看到 `PASS` 且 loss 穩定下降，代表你的 GPU、NVRTC 即時編譯器與 CUDA Graph 全部就緒。

---

## 第三步：打開內建視覺化 Studio（`tkm studio`）
不想一開始就手寫 `.tkm` 檔？Tokamak 內建**零依賴的純 C 網頁工作室**（支援繁體中文、English、日本語）：

```bash
# Windows
tkm.exe studio --port 8080 --open

# Linux（本機或透過 SSH tunnel）
./tkm studio --host 127.0.0.1 --port 8080
```

在 **Tokamak Studio** 裡面你可以：
1. **用拖拉的方式拼模型**：畫布與 `.tkm` 文字檔雙向即時同步。
2. **公式實驗室（Formula Lab）**：直接輸入 `x * sigmoid(w * x)`，立刻畫出 $f(x)$、$f'(x)$、$\partial f/\partial w$ 曲線，並跑 4 階 Richardson 數值梯度檢查。
3. **檢視融合與 VRAM**：一鍵看 `PlasmaGroup` 融合分組，直接在瀏覽器跑 GPU Benchmark。

---

## 第四步：從終端機跑一個內建範例模型
```bash
# 訓練一個迷你 Hybrid SSM + MoE + GQA 模型 50 步
tkm.exe run models/tiny_hybrid_ssm.tkm --batch 16 --steps 50

# 偷看 Tokamak 自動生成的 CUDA C++ 原始碼與靜態 VRAM 記憶體配置圖
tkm.exe inspect models/tiny_hybrid_ssm.tkm --batch 16 --emit generated.cu --emit-arena arena.json
```

**下一步：** 想把最新 arXiv 論文的數學公式直接變成融合 GPU Kernel？前往 **[2. 論文公式 → CUDA](02-Paper-Formula-to-CUDA-zh-TW)**。
