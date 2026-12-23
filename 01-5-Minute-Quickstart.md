🌐 **English** | [繁體中文](01-5-Minute-Quickstart-zh-TW) | [日本語](01-5-Minute-Quickstart-ja)

# 1. 5-Minute Quickstart (Zero Python, Zero Build)

You do **not** need Python, Conda, PyTorch, or CMake to use Tokamak.

## Prerequisites
- An **NVIDIA GPU** (Compute Capability `sm_75` Turing or newer; `sm_80+` Ampere/Ada/Blackwell recommended for BF16 & `mma.sync` FlashAttention-2).
- **NVIDIA CUDA Runtime / Driver** installed (Windows 10/11 or Linux x86_64).

---

## Step 1: Get the Binaries
Download the latest prebuilt archive for your OS from **[GitHub Releases](https://github.com/BSODsystem32/Tokamak/releases)** and extract it.

*(Optional — only if you want to build from source)*:
- **Windows (PowerShell/CMD):** `build.bat core` (builds `tkm.exe` and `tkm_audit.exe`)
- **Linux:** `make`

---

## Step 2: Verify Your GPU in One Command
Run the built-in finite-difference calculus check (`numcheck`) or a quick synthetic training demo:

```bash
# Windows
tkm.exe numcheck
tkm.exe demo

# Linux
./tkm numcheck
./tkm demo
```

If you see `PASS` and decreasing loss, your GPU, NVRTC JIT compiler, and CUDA Graphs are all working.

---

## Step 3: Launch the Built-In Visual Web Studio (`tkm studio`)
Don't want to write `.tkm` files by hand yet? Tokamak ships with a **zero-dependency embedded Web UI** (in English, 繁體中文, and 日本語):

```bash
# Windows
tkm.exe studio --port 8080 --open

# Linux (local or via SSH tunnel)
./tkm studio --host 127.0.0.1 --port 8080
```

Inside **Tokamak Studio**, you can:
1. **Drag-and-drop layers** on a visual canvas and watch the `.tkm` blueprint update live (and vice versa).
2. **Test custom math formulas** in the **Formula Lab**: type `x * sigmoid(w * x)`, see $f(x)$, $f'(x)$, and $\partial f/\partial w$ plotted immediately, and run a 4th-order Richardson numerical gradient check.
3. **Inspect fusion & VRAM** (`PlasmaGroup` fusion overlay) and run live GPU benchmarks with one click.

---

## Step 4: Run a Reference Model from the Terminal
```bash
# Train a tiny Hybrid SSM + MoE + GQA model for 50 steps
tkm.exe run models/tiny_hybrid_ssm.tkm --batch 16 --steps 50

# Peek at the exact CUDA C++ code and static VRAM arena Tokamak generated
tkm.exe inspect models/tiny_hybrid_ssm.tkm --batch 16 --emit generated.cu --emit-arena arena.json
```

**Next:** Ready to turn a formula from a brand-new arXiv paper into a fused GPU kernel? Go to **[2. Paper Formula → CUDA](02-Paper-Formula-to-CUDA)**.
