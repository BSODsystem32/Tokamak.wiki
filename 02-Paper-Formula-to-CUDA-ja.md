🌐 [English](02-Paper-Formula-to-CUDA) | [繁體中文](02-Paper-Formula-to-CUDA-zh-TW) | **日本語**

# 2. 論文の数式を融合 CUDA カーネルに変換（CUDA コード 0 行）

Tokamak 最大の強みはここです。**順伝播（Forward）の数式を 1 行書くだけ**で、記号自動微分コンパイラが自動的に：
1. 厳密な偏微分（$\partial f/\partial x$、$\partial f/\partial w$ など）を導出
2. DAG 共通部分式除去（CSE）で計算グラフを最適化
3. NVRTC で融合 CUDA カーネルへコンパイル（余分な VRAM 読み書きゼロ）

---

## ケース A：カスタム活性化関数（`defop`）

論文で学習可能な活性化関数 $f(x; w) = x \cdot \tanh(\text{softplus}(w \cdot x))$ が提案されたとします。

`my_act.tkm` を作成：
```yaml
input: 1x32x128
optimizer: adamw(beta1=0.9, beta2=0.95, wd=0.01, grad_clip=1.0, loss_scale=dynamic)

# 順伝播の数式だけを書けば OK！df/dx と df/dw は自動生成されます。
defop MyPaperAct(x, w=1.0) = x * tanh(softplus(w * x))

flow:
  h1: FC(256) -> MyPaperAct -> FC(128) -> MyPaperAct
  out: FC(10) -> SoftmaxCE
```

そのまま実行：
```bash
tkm.exe run my_act.tkm --batch 16 --steps 25
```

> **ヒント：** 生成された CUDA コードを見たい場合は `tkm.exe inspect my_act.tkm --batch 16 --emit my_act.cu` を実行してください。

---

## ケース B：カスタム 2 入力 FFN ゲート（Twin-GLU エピローグ融合）

2〜3 入力の新しいゲート付き FFN も定義でき、`OP_FC_TWIN_FUSED` へ自動融合されます：

```yaml
defop SqrtSwiGLU(g, u) = (g * sigmoid(g)) * u * rsqrt(1.0 + u * u)

# flow 内で使用：
ffn: {
  gate: FC(512)
  up  : FC(512)
} -> SqrtSwiGLU -> FC(128)
```

---

## ケース C：カスタム Attention 数式（`GQA` フック）

PTX を書かずに **Tensor Core FlashAttention-2 の内部**で新しい距離減衰・softcap・ALiBi 風バイアス・カスタムマスクを試せます。

`GQA` は 3 つのインライン数式フックに対応しています：
- `score=<DefOp名>` — `(s, q, k, h, nh, seq[, w])` で生の attention logit `s` を変換
- `mask=<DefOp名>` — `(q, k, h, nh, seq)` でカスタムマスクを定義
- `attn_norm=<DefOp名>` — softmax 後の attention 重みを変換

例（FlashAttention-2 内で距離ペナルティ＋softcap）：
```yaml
defop DecayCap(s, q, k, h, nh, seq, w=0.05) = 30.0 * tanh((s - w * abs(q - k)) / 30.0)

# flow 内で使用：
attn: {
  q: FC(128, bias=false) -> RoPE(theta=10000)
  k: FC(64, bias=false)  -> RoPE(theta=10000)
  v: FC(64, bias=false)
} -> GQA(q=2, kv=1, d=64, causal=true, score=DecayCap) -> FC(128, bias=false)
```

---

## ケース D：カスタム状態空間モデル / 線形 Attention（`GatedDeltaNet` フック）

新しい SSM 減衰ゲートや再帰状態更新式を試したい場合、`GatedDeltaNet` の 3 つのフックが 16-step Checkpointed Adjoint JIT へコンパイルされます：
- `decay=<DefOp名>` — 減衰ゲート `(a[, w])`
- `beta=<DefOp名>` — 書き込み強度ゲート `(b[, w])`
- `state_update=<DefOp名>` — 状態更新式 `(s, k, v, u, g, b)`

例：
```yaml
defop SharpDecay(a, w=1.0) = exp(-softplus(w * a))
defop MyBeta(b)            = sigmoid(b)

# flow 内で使用：
ssm: RMSNorm(1e-5) -> GatedDeltaNet(heads=4, d=32, decay=SharpDecay, beta=MyBeta)
```

---

## `defop` で使える数式関数一覧
- **演算子：** `+`, `-`, `*`, `/`, 単項 `+`/`-`/`!`, `()`, `<`, `<=`, `>`, `>=`, `==`, `!=`, `&&`, `||`
- **定数：** `pi`, `fval`
- **25 種類の組み込み関数：** `exp`, `log` / `ln`, `log1p`, `softplus`, `sqrt`, `rsqrt`, `sin`, `cos`, `tanh`, `erf`, `atan`, `abs`, `floor`, `trunc`, `mod`, `step`, `sigmoid`, `silu`, `relu`, `gelu`, `max`, `min`, `pow`, `clamp`, `where(cond, a, b)`

> **数式が発散しないか不安なときは？**
> 学習前に `tkm studio` → **Formula Lab** で曲線と 4 次 Richardson 勾配チェックを確認するか、`tkm.exe numcheck` を実行してください。
> 完全な仕様：[docs/SPEC_DSL.md](https://github.com/BSODsystem32/Tokamak/blob/main/docs/SPEC_DSL.md)。
