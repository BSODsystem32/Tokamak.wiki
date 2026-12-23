🌐 **English** | [繁體中文](02-Paper-Formula-to-CUDA-zh-TW) | [日本語](02-Paper-Formula-to-CUDA-ja)

# 2. Turn a Paper Formula into a Fused CUDA Kernel (Zero CUDA Code)

This is Tokamak's superpower: **you write the forward math once**, and Tokamak's symbolic autodiff compiler automatically:
1. Computes exact partial derivatives ($\partial f/\partial x$, $\partial f/\partial w$, etc.).
2. Simplifies the expression via DAG Common Subexpression Elimination (CSE).
3. Fuses it directly into an NVRTC CUDA kernel (zero extra VRAM reads/writes).

---

## Case A: Custom Activation Function (`defop`)

Suppose a paper proposes a learnable activation $f(x; w) = x \cdot \tanh(\text{softplus}(w \cdot x))$.

Create `my_act.tkm`:
```yaml
input: 1x32x128
optimizer: adamw(beta1=0.9, beta2=0.95, wd=0.01, grad_clip=1.0, loss_scale=dynamic)

# Define the forward formula only! Tokamak derives df/dx and df/dw automatically.
defop MyPaperAct(x, w=1.0) = x * tanh(softplus(w * x))

flow:
  h1: FC(256) -> MyPaperAct -> FC(128) -> MyPaperAct
  out: FC(10) -> SoftmaxCE
```

Run it immediately:
```bash
tkm.exe run my_act.tkm --batch 16 --steps 25
```

> **Tip:** Want to see the exact CUDA kernel Tokamak generated? Run `tkm.exe inspect my_act.tkm --batch 16 --emit my_act.cu`.

---

## Case B: Custom Multi-Input FFN Gate (Fused Twin-GLU Epilogue)

You can also invent new gated FFNs (2 or 3 inputs). Tokamak fuses it right into `OP_FC_TWIN_FUSED`:

```yaml
defop SqrtSwiGLU(g, u) = (g * sigmoid(g)) * u * rsqrt(1.0 + u * u)

# Inside flow:
ffn: {
  gate: FC(512)
  up  : FC(512)
} -> SqrtSwiGLU -> FC(128)
```

---

## Case C: Custom Attention Math (`GQA` Hooks)

Want to test a new attention bias, softcap, ALiBi-like distance penalty, or custom mask **inside Tensor Core FlashAttention-2** without touching PTX?

`GQA` accepts three inline formula hooks:
- `score=<DefOpName>` — transforms each raw attention logit `s` using `(s, q, k, h, nh, seq[, w])`
- `mask=<DefOpName>` — custom boolean/step mask using `(q, k, h, nh, seq)`
- `attn_norm=<DefOpName>` — post-softmax attention weight transform

Example (custom distance decay + softcap inside FlashAttention-2):
```yaml
defop DecayCap(s, q, k, h, nh, seq, w=0.05) = 30.0 * tanh((s - w * abs(q - k)) / 30.0)

# Inside flow:
attn: {
  q: FC(128, bias=false) -> RoPE(theta=10000)
  k: FC(64, bias=false)  -> RoPE(theta=10000)
  v: FC(64, bias=false)
} -> GQA(q=2, kv=1, d=64, causal=true, score=DecayCap) -> FC(128, bias=false)
```

---

## Case D: Custom State-Space / Linear Attention (`GatedDeltaNet` Hooks)

Inventing a new SSM decay gate or recurrent state update rule? `GatedDeltaNet` supports three programmable hooks compiled into its 16-step checkpointed adjoint JIT:
- `decay=<DefOpName>` — gate over `(a[, w])`
- `beta=<DefOpName>` — write-strength gate over `(b[, w])`
- `state_update=<DefOpName>` — recurrence over `(s, k, v, u, g, b)`

Example:
```yaml
defop SharpDecay(a, w=1.0) = exp(-softplus(w * a))
defop MyBeta(b)            = sigmoid(b)

# Inside flow:
ssm: RMSNorm(1e-5) -> GatedDeltaNet(heads=4, d=32, decay=SharpDecay, beta=MyBeta)
```

---

## Supported Math Functions in `defop`
- **Operators:** `+`, `-`, `*`, `/`, unary `+`/`-`/`!`, `()`, `<`, `<=`, `>`, `>=`, `==`, `!=`, `&&`, `||`
- **Constants:** `pi`, `fval`
- **25 Built-in Functions:** `exp`, `log` / `ln`, `log1p`, `softplus`, `sqrt`, `rsqrt`, `sin`, `cos`, `tanh`, `erf`, `atan`, `abs`, `floor`, `trunc`, `mod`, `step`, `sigmoid`, `silu`, `relu`, `gelu`, `max`, `min`, `pow`, `clamp`, `where(cond, a, b)`

> **How do I check my math didn't blow up?**
> Open `tkm studio` → **Formula Lab** to plot $f(x)$ and its derivatives and run a 4th-order Richardson gradcheck before training, or run `tkm.exe numcheck`.
> Full specification: [docs/SPEC_DSL.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/SPEC_DSL.md).
