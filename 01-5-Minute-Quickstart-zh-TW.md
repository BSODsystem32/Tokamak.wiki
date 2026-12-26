🌐 [English](01-5-Minute-Quickstart) | **繁體中文** | [日本語](01-5-Minute-Quickstart-ja)

# 1. 5 分鐘快速上手（免 Python、免編譯）

使用 Tokamak **不需要**安裝 Python、Conda、PyTorch 或 CMake。

## 事前準備
- 一張 **NVIDIA GPU**（架構 `sm_75` Turing 以上；建議 `sm_80+` Ampere / Ada / Blackwell 以啟用 BF16 與 `mma.sync` FlashAttention-2）。
- 已安裝 **NVIDIA 驅動程式 / CUDA Runtime**（Windows 10/11 或 Linux x86_64）。

---

## 第一步：一行指令安裝（或下載預編譯檔）
直接透過 SHA256 校驗的一鍵腳本安裝預編譯版本：

```bash
# Linux (x86_64)
curl -fsSL https://raw.githubusercontent.com/BSODsystem32/Tokamak/main/scripts/install.sh | bash

# Windows (PowerShell x64)
irm https://raw.githubusercontent.com/BSODsystem32/Tokamak/main/scripts/install.ps1 | iex
```

或手動到 **[GitHub Releases](https://github.com/BSODsystem32/Tokamak/releases/latest)** 下載對應作業系統的壓縮檔並解壓。

*（選用——僅在你想從原始碼編譯或安裝純 C SDK 時需要）*：
- **Windows：** `build.bat core`（產出 `tkm.exe` 與 `tkm_audit.exe`）
- **Linux：** `make && sudo make install`（安裝 `tkm`、`libtkm`、`tkm.h`、`pkg-config` `tokamak.pc` 與 CMake `TokamakConfig.cmake`）

---

## 第二步：一行指令確認 GPU 與環境就緒
先跑 `tkm doctor` 檢查 GPU、驅動與 Runtime 相容性、NVRTC 與快取狀態，再跑數值微分驗證（`numcheck`）與合成訓練範例（`demo`）：

```bash
tkm --version
tkm doctor          # 加上 --json 可輸出 JSON 給 CI / 腳本使用
tkm numcheck
tkm demo
```

*（Windows 可使用 `tkm.exe` 或 `tkm`；Linux 若在原始碼目錄直接執行則用 `./tkm`。）*

只要 `tkm doctor` 顯示正常且 `demo` 的 loss 穩定下降，代表你的 GPU、NVRTC 即時編譯器與 CUDA Graph 全部就緒。

---

## 第三步：打開內建視覺化 Studio（`tkm studio`）
不想一開始就手寫 `.tkm` 檔？Tokamak 內建**零依賴的純 C 網頁工作室**（支援繁體中文、English、日本語），支援本機與遠端 SSH 轉發：

```bash
# 本機啟動（自動開瀏覽器）
tkm studio --port 8080 --open

# 遠端 GPU 伺服器（綁定 loopback 並從筆電 SSH 轉發）
tkm studio --host 127.0.0.1 --port 8080
# 在自己電腦執行：ssh -N -L 8080:127.0.0.1:8080 user@gpu-server

# 選用：加上 Token 驗證（多人共用節點建議優先用環境變數）
TKM_STUDIO_TOKEN=your-secret tkm studio --host 0.0.0.0 --port 8080
```

在 **Tokamak Studio** 裡面你可以：
1. **拖拉拼模型與開檔／匯出**：支援開啟或拖放本機 `.tkm` 檔、畫布與文字即時雙向同步，並可一鍵匯出 `.tkm`、生成的 `.cu` 原始碼與 `arena.json`。
2. **公式實驗室（Formula Lab）**：直接輸入 `x * sigmoid(w * x)`，立刻畫出 `f(x)`、`f'(x)`、`∂f/∂w` 曲線，並跑 4 階 Richardson 數值梯度檢查。
3. **檢視融合、VRAM 與 CLI 指令**：一鍵看 `PlasmaGroup` 融合分組與靜態 Arena 配置圖、複製對應的 `tkm run` 指令，並直接在瀏覽器跑 GPU Benchmark。

---

## 第四步：從終端機跑一個內建範例模型
```bash
# 訓練一個迷你 Hybrid SSM + MoE + GQA 模型 50 步
tkm run models/tiny_hybrid_ssm.tkm --batch 16 --steps 50

# 偷看 Tokamak 自動生成的 CUDA C++ 原始碼與靜態 VRAM 記憶體配置圖
tkm inspect models/tiny_hybrid_ssm.tkm --batch 16 --emit generated.cu --emit-arena arena.json
```

**下一步：** 想把最新 arXiv 論文的數學公式直接變成融合 GPU Kernel？前往 **[2. 論文公式 → CUDA](02-Paper-Formula-to-CUDA-zh-TW)**。
