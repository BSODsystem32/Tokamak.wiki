🌐 [English](02-Paper-Formula-to-CUDA) | **繁體中文** | [日本語](02-Paper-Formula-to-CUDA-ja)

# 2. 把論文公式直接變成融合 CUDA Kernel（一行 CUDA 都不用寫）

這是 Tokamak 最大的賣點：**你只要寫一次前向（Forward）數學公式**，Tokamak 的符號自動微分編譯器就會自動：
1. 推導所有精確偏微分（$\partial f/\partial x$、$\partial f/\partial w$ 等）。
2. 用 DAG 公共子表達式消除（CSE）化簡運算圖。
3. 直接編譯並融合進 NVRTC CUDA Kernel（零多餘 VRAM 讀寫）。

---

## 情境 A：自訂激活函數（`defop`）

假設某篇論文提出一個可學習激活函數 $f(x; w) = x \cdot \tanh(\text{softplus}(w \cdot x))$。

建立 `my_act.tkm`：
```yaml
input: 1x32x128
optimizer: adamw(beta1=0.9, beta2=0.95, wd=0.01, grad_clip=1.0, loss_scale=dynamic)

# 只寫前向公式！Tokamak 自動推導 df/dx 和 df/dw。
defop MyPaperAct(x, w=1.0) = x * tanh(softplus(w * x))

flow:
  h1: FC(256) -> MyPaperAct -> FC(128) -> MyPaperAct
  out: FC(10) -> SoftmaxCE
```

直接開跑：
```bash
tkm.exe run my_act.tkm --batch 16 --steps 25
```

> **小技巧：** 想親眼看 Tokamak 幫你生了什麼 CUDA 程式碼？跑 `tkm.exe inspect my_act.tkm --batch 16 --emit my_act.cu`。

---

## 情境 B：自訂雙分支 FFN 門控（融合進 Twin-GLU Epilogue）

你也可以發明新的 2 輸入或 3 輸入 FFN 門控公式，Tokamak 會自動把它融合進 `OP_FC_TWIN_FUSED`：

```yaml
defop SqrtSwiGLU(g, u) = (g * sigmoid(g)) * u * rsqrt(1.0 + u * u)

# 在 flow 內使用：
ffn: {
  gate: FC(512)
  up  : FC(512)
} -> SqrtSwiGLU -> FC(128)
```

---

## 情境 C：自訂 Attention 數學（`GQA` Hook）

想在 **Tensor Core FlashAttention-2 內部**測試新的距離衰減、softcap、ALiBi 類偏置或自訂 Mask，又不想碰 PTX？

`GQA` 支援三個內聯公式 Hook：
- `score=<DefOp名稱>` — 用 `(s, q, k, h, nh, seq[, w])` 改寫每個原始 attention logit `s`
- `mask=<DefOp名稱>` — 用 `(q, k, h, nh, seq)` 自訂布林／階躍遮罩
- `attn_norm=<DefOp名稱>` — softmax 後的 attention 權重變換

範例（在 FlashAttention-2 內直接做距離懲罰 + softcap）：
```yaml
defop DecayCap(s, q, k, h, nh, seq, w=0.05) = 30.0 * tanh((s - w * abs(q - k)) / 30.0)

# 在 flow 內使用：
attn: {
  q: FC(128, bias=false) -> RoPE(theta=10000)
  k: FC(64, bias=false)  -> RoPE(theta=10000)
  v: FC(64, bias=false)
} -> GQA(q=2, kv=1, d=64, causal=true, score=DecayCap) -> FC(128, bias=false)
```

---

## 情境 D：自訂狀態空間模型 / 線性注意力（`GatedDeltaNet` Hook）

想測試新的 SSM 衰減門控或遞迴狀態更新規則？`GatedDeltaNet` 支援三個可程式化 Hook，直接編譯進 16-step Checkpointed Adjoint JIT：
- `decay=<DefOp名稱>` — 衰減門控 `(a[, w])`
- `beta=<DefOp名稱>` — 寫入強度門控 `(b[, w])`
- `state_update=<DefOp名稱>` — 狀態遞迴公式 `(s, k, v, u, g, b)`

範例：
```yaml
defop SharpDecay(a, w=1.0) = exp(-softplus(w * a))
defop MyBeta(b)            = sigmoid(b)

# 在 flow 內使用：
ssm: RMSNorm(1e-5) -> GatedDeltaNet(heads=4, d=32, decay=SharpDecay, beta=MyBeta)
```

---

## `defop` 支援的數學函數速查
- **運算子：** `+`, `-`, `*`, `/`, 一元 `+`/`-`/`!`, `()`, `<`, `<=`, `>`, `>=`, `==`, `!=`, `&&`, `||`
- **常數：** `pi`, `fval`
- **25 個內建函數：** `exp`, `log` / `ln`, `log1p`, `softplus`, `sqrt`, `rsqrt`, `sin`, `cos`, `tanh`, `erf`, `atan`, `abs`, `floor`, `trunc`, `mod`, `step`, `sigmoid`, `silu`, `relu`, `gelu`, `max`, `min`, `pow`, `clamp`, `where(cond, a, b)`

> **怕自己公式寫爆怎麼辦？**
> 先打開 `tkm studio` → **Formula Lab** 畫出曲線並跑 4 階 Richardson 梯度檢查，或直接執行 `tkm.exe numcheck`。
> 完整語法規格：[docs/SPEC_DSL.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/SPEC_DSL.md)。
