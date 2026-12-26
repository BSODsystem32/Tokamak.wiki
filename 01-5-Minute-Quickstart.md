🌐 **English** | [繁體中文](01-5-Minute-Quickstart-zh-TW) | [日本語](01-5-Minute-Quickstart-ja)

# 1. 5-Minute Quickstart (Zero Python, Zero Build)

You do **not** need Python, Conda, PyTorch, or CMake to use Tokamak.

## Prerequisites
- An **NVIDIA GPU** (Compute Capability `sm_75` Turing or newer; `sm_80+` Ampere/Ada/Blackwell recommended for BF16 & `mma.sync` FlashAttention-2).
- **NVIDIA CUDA Runtime / Driver** installed (Windows 10/11 or Linux x86_64).

---

## Step 1: Install in One Line (or Download Prebuilt Binaries)
Install SHA256-verified prebuilt binaries directly:

```bash
# Linux (x86_64)
curl -fsSL https://raw.githubusercontent.com/BSODsystem32/Tokamak/main/scripts/install.sh | bash

# Windows (PowerShell x64)
irm https://raw.githubusercontent.com/BSODsystem32/Tokamak/main/scripts/install.ps1 | iex
```

Or download the archive manually from **[GitHub Releases](https://github.com/BSODsystem32/Tokamak/releases/latest)** and extract it.

*(Optional — only if you want to build from source or install the Pure-C SDK)*:
- **Windows (PowerShell/CMD):** `build.bat core` (builds `tkm.exe` and `tkm_audit.exe`)
- **Linux:** `make && sudo make install` (installs `tkm`, `libtkm`, `tkm.h`, `pkg-config` `tokamak.pc`, and CMake `TokamakConfig.cmake`)

---

## Step 2: Verify Your GPU in One Command
Run `tkm doctor` to check your GPU, driver/runtime compatibility, NVRTC, and cache health, then run a quick calculus check (`numcheck`) or synthetic training demo (`demo`):

```bash
tkm --version
tkm doctor          # add --json for CI / scripts
tkm numcheck
tkm demo
```

*(On Windows, you can run `tkm.exe` or `tkm`; on Linux from a local build directory, use `./tkm`.)*

If `tkm doctor` reports `OK` and `demo` shows decreasing loss, your GPU, NVRTC JIT compiler, and CUDA Graphs are all working.

---

## Step 3: Launch the Built-In Visual Web Studio (`tkm studio`)
Don't want to write `.tkm` files by hand yet? Tokamak ships with a **zero-dependency embedded Web UI** (in English, 繁體中文, and 日本語) that works locally or over SSH port-forwarding:

```bash
# Local (opens browser automatically)
tkm studio --port 8080 --open

# Remote GPU server (loopback + SSH tunnel from your laptop)
tkm studio --host 127.0.0.1 --port 8080
# On your laptop: ssh -N -L 8080:127.0.0.1:8080 user@gpu-server

# Optional: protect with a shared token (prefer env var on shared nodes)
TKM_STUDIO_TOKEN=your-secret tkm studio --host 0.0.0.0 --port 8080
```

Inside **Tokamak Studio**, you can:
1. **Drag-and-drop layers & open/export files**: Open or drag-drop local `.tkm` files, edit visually with live `.tkm` sync, and export `.tkm`, generated `.cu`, or `arena.json` in one click.
2. **Test custom math formulas** in the **Formula Lab**: type `x * sigmoid(w * x)`, see `f(x)`, `f'(x)`, and `∂f/∂w` plotted immediately, and run a 4th-order Richardson numerical gradient check.
3. **Inspect fusion, VRAM & CLI one-liners**: View the `PlasmaGroup` fusion overlay and static Arena map, copy the exact `tkm run` CLI command, and run live GPU benchmarks.

---

## Step 4: Run a Reference Model from the Terminal
```bash
# Train a tiny Hybrid SSM + MoE + GQA model for 50 steps
tkm run models/tiny_hybrid_ssm.tkm --batch 16 --steps 50

# Peek at the exact CUDA C++ code and static VRAM arena Tokamak generated
tkm inspect models/tiny_hybrid_ssm.tkm --batch 16 --emit generated.cu --emit-arena arena.json
```

**Next:** Ready to turn a formula from a brand-new arXiv paper into a fused GPU kernel? Go to **[2. Paper Formula → CUDA](02-Paper-Formula-to-CUDA)**.
