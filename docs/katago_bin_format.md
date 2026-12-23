# KataGo `.bin.gz` 权重文件二进制格式与网络结构规格

面向纯 Rust（零依赖）加载器 + CPU 推理实现的逐字节规范。
覆盖 modelVersion **7 ~ 15**（重点：b18c384nbt 系列，含人类 SL 模型 b18c384nbt-humanv0）。

所有结论均有源码出处；无法双重验证的点单独列入第 14 节"不确定点清单"。

---

## 0. 重要澄清：文件里的 "version" 到底是什么

`.bin.gz` 文件头里写入的 `modelVersion`（int 文本 token）与你平时听说的 "V7/V8" **不是一回事**：

- **modelVersion**（文件头第 2 个 token）：序列化格式/训练特性的版本号，3~17。
- **输入特征版本 (inputsVersion)**：由 modelVersion 映射得到（`NNModelVersion::getInputsVersion`）。
  modelVersion 7 → 特征 V6（22 空间 + 16 全局）；modelVersion 8~17 → 特征 V7（22 空间 + 19 全局）。
  出处：`cpp/neuralnet/modelversion.cpp:35-81`，`cpp/neuralnet/nninputs.h:92-105`。

**实测（下载了真实文件、解析头部得到）的常见网络 modelVersion**：

| 网络 | modelVersion | 输入特征 | 实测证据 |
|---|---|---|---|
| g170-b20c256x2 / g170-b40c256x2（g170 系列） | **8** | V7 (22+19) | 已完整解析 87MB 文件 |
| kata1-b40c256 / b60c320（kata1 前期） | **10** | V7 | 头部实测 |
| b18c384nbt-uec（2022-11 强自对弈网络） | **11** | V7 | 已完整解析 98MB 文件 |
| **b18c384nbt-humanv0（人类 SL 模型）** | **15** | V7 + 192 元数据通道 | 已完整解析 99MB 文件 |
| kata1-b28c512nbt（2024-2026 主力） | **15** | V7 | 头部实测 |
| kata1-b28c512nbt-v16 | 16 | V7 | 头部实测 |
| kata1-tf3-b11c768（transformer） | 17 | V7 | 头部实测 |

即：**b18c384nbt 系列并不是 modelVersion 7/8**。你所说的 "v7/v8" 如果指 modelVersion，
那对应的是 g170 老网络（v8）和 2020 年早期 kata1 网络（v7，现已基本绝迹）；如果指
"V7 特征 / V8 网络" 的俗称，那 b18c384nbt 系列属于后者。本文档把 v7→v15 的所有
版本分支全部写清，两条路都覆盖。

modelVersion 语义总表（出处：`cpp/neuralnet/modelversion.cpp:9-24` 的官方注释）：

```
3  = V3 特征（最老的受支持版本）
4  = V3 特征 + scorebelief 训练头
5  = V4 特征（current territory 只标 pass-alive）
6  = V5 特征（禁用 fancy features）
7  = V6 特征（新规则配置）           ← sv3 输出 2 个
8  = V7 特征（unbalanced training、button go、lead、variance time） ← sv3 输出 4 个
9  = V7 特征 + shortterm value error  ← sv3 输出 6 个
10 = V7 特征（shortterm error 更正确）
11 = V7 特征（激活函数从文件读取；此前一律 ReLU）
12 = V7 特征（optimistic policy head，policyOut=2）
13 = V7 特征（文件头含 postProcess 缩放参数）
14 = V7 特征（shortterm error 平方 softplus 缩放）
15 = V7 特征（pass 输出改两层 MLP；trunk 头加 trunkNormKind 等槽位；SGF 元数据编码器）← humanv0
16 = V7 特征（policy head 输出 4 通道：+Q 值）
17 = V7 特征（去掉 Q 值；引入 transformer 块与 RMSNorm trunk tip）
```

---

## 1. 文件总体结构

`.bin.gz` = 标准 **gzip** 流（RFC 1952；解压后是 KataGo 所谓 "hacky" 混合格式）。
gzip 头中带有原始文件名（如 `model.bin`），解压时忽略即可。

解压后的字节流 = **ASCII 文本 token 序列**，穿插 **二进制浮点块**：

- **标量元数据（层名、整数、BN epsilon 等）全部是文本**，以 C++ `istream >> x`
  的方式读取 = 跳过任意空白（空格、\t、\r、\n、\v、\f）后读一段非空白连续字节。
- **权重数组**写成：可选空白 + 字面量 `@BIN@`（5 字节 ASCII）+ `N × 4` 字节
  **小端 IEEE754 float32**（无长度字段——N 由上层形状推出）。
- 读取 `@BIN@` 的逻辑：先逐字节读直到遇到 `@`（期间最多允许 100 个空白字符），
  再读 4 字节必须是 `BIN@`。出处：`cpp/neuralnet/desc.cpp:47-99`（master），
  `cpp/neuralnet/desc.cpp:36-79`（v1.7.0，逐字相同）。
- **没有 magic 字符串、没有二进制文件头**。文件第一个 token 就是模型名（如
  `b18c384nbt-humanv0`），第二个 token 是 modelVersion。
- 文件末尾有一个多余的 `\n`（实测 uec/humanv0/b20c256x2 三个文件解压后长度
  = 解析消费长度 + 1 字节，该字节为 0x0A）。解析器读到结构结束即可，忽略剩余空白。
- 后端按扩展名决定 `.bin(.gz)` 按二进制浮点读、`.txt(.gz)` 按纯文本浮点读；
  Rust 实现只需支持 `.bin.gz`。出处：`cpp/neuralnet/desc.cpp:2905-2971`
  `ModelDesc::loadFromFileMaybeGZipped`。
- 大小端：C++ 读取后在大端机器上逐 float 翻转字节；x86/ARM 小端直接 memcpy。
- C++ 加载时会检查每个 float 有限（NaN/Inf 报错）并把**次正规数 flush 为 0**
  （`desc.cpp:92-98`，纯性能优化，数值影响可忽略）。
- C++ 加载完成后还会做 `transformToReduceActivations()`（把 |scale|<1 的 BN 缩放
  折叠进前层卷积）。这是**数学等价**的变换（BN 仍按 act(mergedScale·x+mergedBias)
  计算），Rust 实现直接算合并后的 BN 即可，无需复刻。

### Rust 加载器需要的两个原语

```rust
fn next_token(&mut self) -> String   // 跳过 [ \t\r\n\x0b\x0c]* ，取连续非空白段
fn read_float_block(&mut self, n: usize) -> Vec<f32>
    // 跳过空白 -> 断言接下来 5 字节 == b"@BIN@" -> 读 4n 字节 -> f32::from_le_bytes 逐个转换
```

---

## 2. 顶层读取顺序（含版本分支）

出处：`cpp/neuralnet/desc.cpp:2501-2683` `ModelDesc::ModelDesc(istream&, sha256, binaryFloats)`
（master）；v1.7.0 版本（`v1_7/desc.cpp:977-1042`）对 v7/v8 分支逐字段一致，双源验证。

```
read_token -> modelName                      // 任意字符串（层名中不含空白）
read_int  -> modelVersion                    // 3..17；否则报错
read_int  -> numInputChannels                // 空间特征平面数：v7=22, v8+=22（V7）
                                             //   ——必须 == trunk.initialConv.inChannels
read_int  -> numInputGlobalChannels          // 全局特征数：v7=16, v8+=19
                                             //   ——必须 == trunk.initialMatMul.inChannels

if modelVersion >= 13:                       // ModelPostProcessParams，7 个文本 float
    read_float -> tdScoreMultiplier          // humanv0 实测值见 §8
    read_float -> scoreMeanMultiplier
    read_float -> scoreStdevMultiplier
    read_float -> leadMultiplier
    read_float -> varianceTimeMultiplier
    read_float -> shorttermValueErrorMultiplier
    read_float -> shorttermScoreErrorMultiplier
else:                                        // v7/v8 走默认值
    使用默认: {20.0, 20.0, 20.0, 20.0, 40.0, 0.25, 30.0, outputScale=1.0}
    // 出处 desc.cpp:2450-2459；注意默认 shorttermScoreErrorMultiplier=30，
    // 而 humanv0 文件里写的是 150.0 —— 所以 v13+ 必须读文件值

if modelVersion >= 15:
    read_int -> metaEncoderVersion            // 0 或 1；1 = 带 192 通道 SGF 元数据编码器
    read_int -> preferPassAliveUnderSuicideRules      // 0/1
    read_int -> preferExcludeTerritoryAdjacentToAtari // 0/1
    read_int x5 -> 预留槽位（必须为 0，否则报"unknown model option D..H"）
else: metaEncoderVersion=0

Trunk      = read_trunk(modelVersion, metaEncoderVersion)
PolicyHead = read_policy_head(modelVersion)
ValueHead  = read_value_head(modelVersion)
// 文件到此结束（允许尾部空白/换行）

// 派生量（不读文件）：
numPolicyChannels      = PolicyHead.policyOutChannels
numValueChannels       = ValueHead.v3Mul.outChannels        // 恒为 3
numScoreValueChannels  = ValueHead.sv3Mul.outChannels       // 2/4/6 视版本
numOwnershipChannels   = ValueHead.vOwnershipConv.outChannels // 恒为 1
numInputMetaChannels   = metaEncoderVersion==1 ? 192 : 0    // modelversion.cpp:83-89
```

humanv0 实测头部 token 流（前 32 个）：
```
b18c384nbt-humanv0  15  22  19  20.0 20.0 20.0 20.0 40.0 0.25 150.0
1  0  0  0 0 0 0 0 0   trunk  18  384  192  128  64  64  0  0 0 0 0 0  model.conv_spatial ...
```

---

## 3. 层记录格式（所有层都是"名字 + 参数"的文本 token + @BIN@ 块）

以下每个小节的读取顺序 = 文件里的精确顺序。出处均为 master `cpp/neuralnet/desc.cpp`，
v1.7.0 `desc.cpp` 交叉验证（对 v7/v8 完全一致）。

### 3.1 ConvLayerDesc（`desc.cpp:119-173`）

```
read_token -> name
read_int -> convYSize          // 滤波高（奇数）
read_int -> convXSize          // 滤波宽（奇数）
read_int -> inChannels
read_int -> outChannels
read_int -> dilationY          // 实际文件里恒为 1（b18c384nbt 系列为 1x1/3x3 卷积）
read_int -> dilationX
read_float_block(convYSize*convXSize*inChannels*outChannels) -> weights
```

**权重文件顺序是 `y, x, ic, oc`（oc 最内/最快）**，源码注释原文：
"Model file order is y,x,ic,oc"（`desc.cpp:150`）。
C++ 读入后重排为 oc-major 内存布局 `weights[oc][ic][y][x]`。Rust 可以直接按文件序索引：

```
raw[(y*convXSize + x)*inChannels + ic] * outChannels + oc
```

前向卷积输出（零填充、 dilation 展开）：
`out[n][oc][yy][xx] = Σ y,x,ic in[n][ic][yy+dy*dil-…][…] * raw[...]`，出界按 0。

### 3.2 BatchNormLayerDesc（`desc.cpp:226-272`）

```
read_token  -> name
read_int    -> numChannels
read_float  -> epsilon        // 文本 float；实测 b18c384nbt 系列为 1e-20
read_int    -> hasScale       // 0/1
read_int    -> hasBias        // 0/1
read_float_block(numChannels) -> mean        // 总是读
read_float_block(numChannels) -> variance    // 总是读
if hasScale: read_float_block(numChannels) -> scale   else scale ≡ 1.0
if hasBias : read_float_block(numChannels) -> bias    else bias  ≡ 0.0
```

注意：**mean 和 variance 永远存在于文件中**（即使 fson 网络 hasScale=0、
实际用的是固定方差），scale/bias 数组按标志位可选。这是最容易踩的坑之一。

推理时合并（`desc.cpp:300-307` `computeMerged`）：
```
mergedScale[c] = scale[c] / sqrt(variance[c] + epsilon)
mergedBias[c]  = bias[c]  - mergedScale[c] * mean[c]
out = act( mergedScale * in + mergedBias )     // 掩码外位置输出 0（见 §9）
```

### 3.3 ActivationLayerDesc（`desc.cpp:400-421`）

```
read_token -> name
if modelVersion >= 11:
    read_token -> kind    // "ACTIVATION_IDENTITY" | "ACTIVATION_RELU"
                         // | "ACTIVATION_MISH" | "ACTIVATION_SILU"
else:
    激活恒为 RELU（文件中没有 kind token！）
```

激活函数数学定义（`cpp/neuralnet/activations.h:4-14`，eigenbackend.cpp:666-694）：
```
RELU:     max(x, 0)
MISH:     x * tanh(softplus(x))，softplus 稳定实现：
          softplus(x) = log1p(exp(min(x,20))) + max(x,20) - 20
SILU:     x / (exp(-x) + 1)
IDENTITY: x
```
b18c384nbt 系列全部为 MISH（humanv0 的 pass 激活是 IDENTITY）；
g170 v8 系列全部为 ReLU（文件中无激活 token）。

### 3.4 MatMulLayerDesc（`desc.cpp:469-502`）

```
read_token -> name
read_int -> inChannels
read_int -> outChannels
read_float_block(inChannels*outChannels) -> weights
```
**文件顺序 `ic, oc`（oc 最快）**："Model file order is ic,oc"（`desc.cpp:485`），
`weights[ic*outChannels + oc]`。前向：`out[oc] = Σ_ic in[ic] * w[ic*outC+oc]`。

### 3.5 MatBiasLayerDesc（`desc.cpp:541-558`）

```
read_token -> name
read_int -> numChannels
read_float_block(numChannels) -> weights    // 加性偏置
```

---

## 4. Trunk（`desc.cpp:1707-1806` `TrunkDesc::TrunkDesc`）

```
read_token -> name                    // 恒为 "trunk"
read_int -> numBlocks                 // trunk 顶层块数（b18c384nbt=18；b20c256=20）
read_int -> trunkNumChannels          // C（384 / 256）
read_int -> midNumChannels            // M；普通 convnet == trunkC；
                                      //   nbt 网络 == trunkC/2（192）
read_int -> regularNumChannels        // gpool 块中 regularConv 的输出通道（384nbt:128）
read_int -> dilatedNumChannels        // v7/v8 时代语义见下；master 中标记 unused
read_int -> gpoolNumChannels          // G：gpool 卷积输出通道（64）

if modelVersion >= 15:
    read_int -> trunkNormKind          // 0 = BatchNorm（本文范围）, 1 = RMSNorm（v17 tf 网）
    read_int x5 -> 预留（必须为 0）

read_conv    -> initialConv           // in=numInputChannels, out=trunkC；
                                      //   g170 系为 5x5，b60c320 之后为 3x3
read_matmul  -> initialMatMul         // in=numInputGlobalChannels, out=trunkC

if metaEncoderVersion > 0:
    read_sgf_metadata_encoder()        // 见 §4.1（humanv0 必需）

for i in 0..numBlocks:                 // 块栈，见 §5
    read_token -> kind
    ...按 kind 读块...

if trunkNormKind == 0:
    read_bn         -> trunkTipBN      // numChannels == trunkC
read_activation    -> trunkTipActivation
```

**v7/v8 时代的额外约束**（v1.7.0 `desc.cpp:544-545`，master 已删除该检查）：
`midNumChannels == regularNumChannels + dilatedNumChannels`。
g170 b20c256x2 实测：256 == 192 + 64 ✓。b18c384nbt 实测：mid=192, regular=128,
dilated=64 → 192 == 128+64 也成立（该字段在 v11+ 文件里仍写入但 master 不再用）。

### 4.1 SGFMetadataEncoderDesc（`desc.cpp:1609-1646`，仅 metaEncoderVersion≥1）

```
read_token   -> name                       // humanv0 实测 "model.sgf_metadata_encoder"
read_int     -> numInputMetaChannels       // 必须 == 192
read_matmul  -> mul1      // humanv0: 192 -> 384
read_matbias -> bias1     // 384
read_activation -> act1   // MISH
read_matmul  -> mul2      // 384 -> 384
read_matbias -> bias2     // 384
read_activation -> act2   // MISH
read_matmul  -> mul3      // 384 -> 384（== trunkC，无 bias 无激活）
```
前向（eigenbackend.cpp:1659-1678）：`y = mul3(act2(mul2(act1(mul1(meta)+b1))+b2))`，
输出 [trunkC] 向量，与 initialMatMul 的输出一样**加到每个棋盘位置**上。

---

## 5. 块类型（trunk 块栈 & nested 内部块栈共用同一套 kind）

块栈读取（master `desc.cpp:1482-1600` `parseResidualBlockStack`）：
每块先 `read_token -> kind`，kind ∈：

| kind 串 | 常量 | 出现范围 |
|---|---|---|
| `ordinary_block` | 0 | 全部版本 |
| `gpool_block` | 2 | 全部版本 |
| `nested_bottleneck_block` | 3 | v11+（b18c384nbt 起） |
| `dilated_block` | — | **仅 v7/v8 及更早**（v1.7.0 支持；**master 已删除，遇到会报错**） |
| `transformer_attention_block` / `transformer_ffn_block` | 4/5 | 仅 v17，本文不展开 |

### 5.1 ordinary_block（ResidualBlockDesc，`desc.cpp:589-616`）

```
read_token       -> name
read_bn          -> preBN
read_activation  -> preActivation
read_conv        -> regularConv     // v8: trunkC->midC；nbt 内部: M->M (3x3)
read_bn          -> midBN           // numChannels == regularConv.outChannels
read_activation  -> midActivation
read_conv        -> finalConv       // -> trunkC（nbt 内部 -> M）
```
前向（eigenbackend.cpp:962-1005）：
`trunk += finalConv(act2(midBN(regularConv(act1(preBN(trunk))))))`（残差累加）。

### 5.2 gpool_block（GlobalPoolingResidualBlockDesc，`desc.cpp:675-725`）

```
read_token       -> name
read_bn          -> preBN
read_activation  -> preActivation
read_conv        -> regularConv     // v8: trunkC->regularNumChannels；nbt 内: M->(M-G)
read_conv        -> gpoolConv       // -> gpoolNumChannels (G)
read_bn          -> gpoolBN         // G
read_activation  -> gpoolActivation
read_matmul      -> gpoolToBiasMul  // in = 3*G, out = regularConv.outChannels
read_bn          -> midBN           // == regularConv.outChannels
read_activation  -> midActivation
read_conv        -> finalConv       // -> trunkC（nbt 内 -> M）
```
前向（eigenbackend.cpp:1042-1088）：
```
t    = act1(preBN(trunk))
reg  = regularConv(t)
gp   = actG(gpoolBN(gpoolConv(t)))
pool = gpool_stats(gp)                      // [mean(G) | scaled(G) | max(G)]，见 §9.3
bias = gpoolToBiasMul(pool)                 // [regularConv.outChannels]
mid  = act2(midBN(reg + bias_broadcast))    // bias 广播到每个位置
trunk += finalConv(mid)
```

### 5.3 nested_bottleneck_block（`desc.cpp:806-841`；v11+）

```
read_token       -> name
read_int         -> numInnerBlocks            // b18c384nbt: 2；nbt3(tf3): 3
read_bn          -> preBN                     // trunkC
read_activation  -> preActivation
read_conv        -> preConv                   // 1x1: trunkC -> M (384->192)
read_block_stack -> 嵌套块栈 numInnerBlocks 个（kind 同上，通道为 M）
read_bn          -> postBN                    // M
read_activation  -> postActivation
read_conv        -> postConv                  // 1x1: M -> trunkC
```
前向（eigenbackend.cpp:1125-1174）：
```
inner = preConv(act(preBN(trunk)))            // C -> M
inner = inner_block_stack(inner)              // 在 M 通道上跑子块
trunk += postConv(act(postBN(inner)))         // M -> C，残差累加
```

### 5.4 dilated_block（**仅 v7/v8**；DilatedResidualBlockDesc，v1.7.0 `desc.cpp:375-410`）

```
read_token       -> name
read_bn          -> preBN
read_activation  -> preActivation
read_conv        -> regularConv      // trunkC -> regularNumChannels
read_conv        -> dilatedConv      // trunkC -> dilatedNumChannels（带 dilation 的卷积）
read_bn          -> midBN            // == regularConv.out + dilatedConv.out
read_activation  -> midActivation
read_conv        -> finalConv        // midC -> trunkC
```
前向 = 两卷积并联后 concat，再 BN/act/conv（结构与 gpool 类似但没有池化分支）。
**注意**：g170 实测网络（b20c256x2）不含 dilated 块（17 ordinary + 3 gpool）。
是否存在于个别 v7/v8 文件未验证；master 已不支持。若你的目标只有 g170 + b18c384nbt
系列，可以不实现（遇到 `dilated_block` 直接报错即可，与 master 行为一致）。

---

## 6. PolicyHead（`desc.cpp:2089-2193`）

```
read_token -> name                       // "model.policy_head"
// policyOutChannels 不从文件读（除 v17 外）：
//   v<12: 1（普通 policy）
//   v12~15: 2（第 2 通道 = optimistic policy）
//   v16: 4（+Q 值，本文范围外的过渡版本）
//   v17: 从文件读 int + 3 个预留 int（2 或 4）
if modelVersion >= 17: read_int x4（policyOutChannels + 3 个必须为 0 的槽位）

read_conv       -> p1Conv        // 1x1: trunkC -> P      (b18c384nbt P=48; b20c256 P=48)
read_conv       -> g1Conv        // 1x1: trunkC -> G      (G=48)
read_bn         -> g1BN          // G
read_activation -> g1Activation
read_matmul     -> gpoolToBiasMul   // 3G -> P
read_bn         -> p1BN          // P
read_activation -> p1Activation
read_conv       -> p2Conv        // 1x1: P -> policyOutChannels
read_matmul     -> gpoolToPassMul  // 3G -> (v>=15 ? P : policyOutChannels)
if modelVersion >= 15:
    read_matbias    -> gpoolToPassBias  // P
    read_activation -> passActivation   // humanv0 实测 = IDENTITY
    read_matmul     -> gpoolToPassMul2  // P -> policyOutChannels
```

前向（eigenbackend.cpp:1812-1856）：
```
p1  = p1Conv(trunk)                    // [N,H,W,P]
g1  = gpoolConv... 具体: g1 = g1Conv(trunk); g1 = actG(g1BN(g1))
pool = gpool_stats(g1)                 // [N, 3G]，布局 [mean(G),scaled(G),max(G)]
bias = gpoolToBiasMul(pool)            // [N,P] 广播加到每个位置
h   = actP(p1BN(p1 + bias))
policy_logits = p2Conv(h)              // [N,H,W,K]

pass = gpoolToPassMul(pool)            // [N,P]  (v>=15)
if v>=15: pass = gpoolToPassMul2( passAct( pass + gpoolToPassBias ) )  // [N,K]
else:     pass = gpoolToPassMul(pool)  // [N,1] 直接就是 pass logit
```

形状约束（加载时校验，可用于自检）：
`gpoolToBiasMul.in == 3*G`，`gpoolToBiasMul.out == P == p1BN.numChannels == p2Conv.in`，
`p2Conv.out == policyOutChannels`，`gpoolToPassMul.in == 3*G`；
v>=15 时 `gpoolToPassMul.out == P == p1Conv.out == gpoolToPassMul2.in`，
`gpoolToPassMul2.out == policyOutChannels`。

---

## 7. ValueHead（`desc.cpp:2280-2376`）

```
read_token -> name                    // "model.value_head"
if modelVersion >= 17: read_int x3（必须为 0 的槽位）

read_conv       -> v1Conv            // 1x1: trunkC -> V (uec V=48, humanv0 V=96, b20c256 V=48)
read_bn         -> v1BN              // V
read_activation -> v1Activation
read_matmul     -> v2Mul             // 3V -> W   (W=128 uec/humanv0, 112 b20c256)
read_matbias    -> v2Bias            // W
read_activation -> v2Activation
read_matmul     -> v3Mul             // W -> 3
read_matbias    -> v3Bias            // 3
read_matmul     -> sv3Mul            // W -> 2(v7) / 4(v8) / 6(v9+)
read_matbias    -> sv3Bias
read_conv       -> vOwnershipConv    // 1x1: V -> 1
```

前向（eigenbackend.cpp:1899-1934）：
```
v1  = actV(v1BN(v1Conv(trunk)))                  // [N,H,W,V]
pool = value_pool(v1)                            // [N,3V] = [mean(V), scaled(V), scaled2(V)]
h   = act2(v2Mul(pool) + v2Bias)                 // [N,W]
value_logits      = v3Mul(h)  + v3Bias           // [N,3]  = [plaWin, plaLoss, plaNoResult]
scorevalue_logits = sv3Mul(h) + sv3Bias          // [N,S], S=2/4/6
ownership_logits  = vOwnershipConv(v1)           // [N,H,W,1]
```

sv3 输出语义（视角 = **行棋方**；eigenbackend.cpp:2408-2448 + nneval.cpp:1429-1543）：

| 版本 | S | 通道含义（原始 logit，需后处理） |
|---|---|---|
| v7 | 2 | [0]=scoreMean(×20 后为目数) [1]=scoreStdev(softplus 后 ×20) |
| v8 | 4 | + [2]=lead(×20) [3]=varTimeLeft(softplus 后 ×40) |
| v9+ | 6 | + [4]=shorttermWinlossError [5]=shorttermScoreError（softplus 变换见 §10） |

v3 输出 `[plaWin, plaLoss, plaNoResult]`：**softmax 后才是概率**，且是行棋方视角。

---

## 8. 三个实测文件的完整解析结果（可直接当测试向量）

用本文规则写的解析器逐字节验证（消费字节 = 文件长 - 1，仅差结尾 `\n`）：

### b18c384nbt-humanv0（人类 SL 模型，modelVersion 15）
```
postProcess = [20.0, 20.0, 20.0, 20.0, 40.0, 0.25, 150.0]
metaEncoderVersion=1, 其余标志全 0
trunk: 18 个 nested_bottleneck_block；C=384, M=192, regular=128, gpool=64
       每个 nested: preBN(384) + preConv 1x1 384->192 + 2 个内块 + postBN(192) + postConv 1x1 192->384
       内块: 块 2,5,8,11,14 的第 1 内块为 gpool(3x3 192->128, 3x3 192->64, mm 192x128, 3x3 128->192)
             其余为 ordinary(3x3 192->192 ×2)
trunkTipBN(384, eps=1e-20, hasScale=1, hasBias=1) + MISH
policy: p1 1x1 384->48, g1 1x1 384->48, g1BN(48,bias-only)+MISH, mm 144x48,
        p1BN(48,bias-only)+MISH, p2 1x1 48->2, pass: mm 144x48 + bias48 + IDENTITY + mm 48x2
value:  v1 1x1 384->96, v1BN(96)+MISH, mm 288x128, bias128, MISH,
        mm 128x3, mm 128x6, vownership 1x1 96->1
meta:   mm 192x384, bias384, MISH, mm 384x384, bias384, MISH, mm 384x384
全部 BN eps=1e-20；除 trunkTipBN(scale=1,bias=1) 外都是 hasScale=0,hasBias=1
```

### b18c384nbt-uec-20221121b（自对弈强网络，modelVersion 11）
同 humanv0 的 trunk 结构（18 nbt，同样 5 个 gpool 内块）；差异：
```
无 postProcess 字段（默认值）、无 metaEncoder、无 trunkNormKind 槽位
激活 kind token 自 v11 起存在，实测全 MISH
policyOut=1（p2 48->1；pass 为单层 mm 144x1，无 bias/act/mul2）
value V=48（mm 144x128）；sv3 输出 6（v11≥9）
无 optimistic 通道
```

### g170-b20c256x2（modelVersion 8）
```
trunk: 20 块 = 17 ordinary + 3 gpool；C=256, mid=256, regular=192, dilated=64(仅计数), G=64
initialConv = 5x5 22->256（g170 系为 5x5！）
激活：文件中无 kind token，一律 ReLU
policy: p1 1x1 256->48, g1 1x1 256->48, mm 144x48, p2 48->1, pass mm 144x1（单层）
value: v1 1x1 256->48, mm 144x112, v3 112x3, sv3 112x4, ownership 48->1
trunkTipBN(256, scale=0, bias=1) + ReLU
层名为 TensorFlow 风格（p1/intermediate_conv/w, matmulg2w, trunk/norm ...）
```

参数量核对：`getNumParameters()` 只计可学习参数（conv/matmul/bias + BN 的 scale/bias，
**不含 mean/var**），uec 由 KataGo 日志报告 26,326,793，与文件内容一致。

---

## 9. 前向传播伪代码（含掩码与池化公式）

参考实现：`cpp/neuralnet/eigenbackend.cpp`（官方 CPU 后端，结构最直白）。

### 9.0 输入布局与掩码

- 空间输入：单样本 NCHW `[C=22][nnY][nnX]`，`pos = y*nnXLen + x`。
  nnXLen/nnYLen 是推理缓冲尺寸（通常 = 棋盘尺寸，也可大于棋盘做 padding）。
- **掩码 = 空间输入的第 0 通道**（on-board 特征平面）：`mask[n][pos] = 1`（在棋盘内）
  或 0（padding）。`maskSum[n] = Σ mask` = 实际棋盘点数（eigenbackend.cpp:2001-2002,125-135）。
- 棋盘外的所有输入特征为 0；卷积在整个 nnX×nnY 网格上做，**边界外零填充**；
  BN+激活后把掩码外位置清零（eigenbackend.cpp:630-647）。

### 9.1 基础层

```
conv(x, w):  out[n][oc][y][x] = Σ_{dy,dx,ic} x[n][ic][y+dy*dilationY-…][…]
             * raw_w[((dy*CX+dx)*IC+ic)*OC+oc]      // 文件序 y,x,ic,oc
             // 出界取 0；可选 accumulate 参数用于残差累加

bn_act(x, bn, act):  y[pos][c] = act(mergedScale[c]*x[pos][c] + mergedBias[c])
                     掩码外: y[pos][*] = 0

matmul_row(in, w):   out[oc] = Σ_ic in[ic] * w[ic*outC + oc]    // 对 [N,·] 的每行
matbias_row(v, b):   v[c] += b[c]
broadcast_add(spatial, vec): spatial[n][pos][c] += vec[n][c]    // 每位置加同一向量
```

### 9.2 trunk

```
trunk = conv(input, initialConv)                       // [N,nnY,nnX,C]
g     = matmul_row(globalInput, initialMatMul)         // [N,C]
trunk += broadcast(g)
if metaEncoder:  m = meta_mlp(metadataInput /*[N,192]*/); trunk += broadcast(m)

for block in blocks:                                   // §5 各类型
    trunk = block(trunk)

trunk = bn_act(trunk, trunkTipBN, trunkTipActivation)  // 最终 norm+act
```

### 9.3 gpool 池化统计（eigenbackend.cpp:153-188 `poolRowsGPool`）

对每个样本 n、每通道 c（输入已是 BN+act 后，掩码外为 0）：
```
mean[c]   = Σ_pos x[pos][c] / maskSum          // 实际点数
scaled[c] = mean[c] * (sqrt(maskSum) - 14.0) * 0.1
max[c]    = max_pos( x[pos][c] + mask[pos] - 1.0 )   // 掩码外值等效为 -1，
                                                      // 因激活输出≥0 时必小于有效位
输出向量布局（重要！）: [ mean(G) | scaled(G) | max(G) ]，统计量在外层、通道在内层
```
（14.0 与 0.1 为硬编码。）

### 9.4 value 头池化（eigenbackend.cpp:190-213 `poolRowsValueHead`）

```
mean[c]    = Σ_pos x[pos][c] / maskSum
scaled[c]  = mean[c] * (sqrt(maskSum) - 14.0) * 0.1
scaled2[c] = mean[c] * ((sqrt(maskSum)-14.0)^2 * 0.01 - 0.1)
输出布局: [ mean(V) | scaled(V) | scaled2(V) ]
```

### 9.5 整体

```
fn forward(spatial[22×Y×X], global[19], meta[192]?, symmetry=0, policyOptimism=0):
    (可选) 对 spatial 施加 symmetry（0=恒等；位定义见 nninputs.h:201-229：
           bit0 flipY, bit1 flipX, bit2 transpose，按此顺序）
    trunk = §9.2
    policyPos, policyPass = §6 前向
    value, scoreValue, ownership = §7 前向
    (可选) 对 policyPos/ownership 施加逆 symmetry

    // optimistic 混合（v12+，K=2；eigenbackend.cpp:2378-2387）
    logit[i] = p[i][0] + (p[i][1] - p[i][0]) * policyOptimism
    passLogit 同理

    输出（全部是 logit / 原始值，未 softmax）：
      policyLogits[0..Y*X]  位置序 pos=y*nnX+x；policyLogits[Y*X] = pass
      valueLogits[3]        = [plaWin, plaLoss, plaNoResult]
      svLogits[2/4/6]       = §7 表
      ownership[Y*X]        （tanh 前的值）
```

---

## 10. 输出后处理（nneval.cpp:1268-1576）

引擎侧把 raw 输出转成可用值（Rust 推理建议照抄）：

```
设 P = postProcessParams（v13+ 从文件读，否则默认值，见 §2）

// policy：
logit *= P.outputScaleMultiplier / nnPolicyTemperature        // 默认温度 1.0
非法着法 logit = -1e30（或事后置 -1）；softmax over 合法着法。

// value（行棋方视角 → 白方视角）：
softmax([win,loss,noResult] * P.outputScaleMultiplier)
白方视角: 白胜 = (行棋方==白 ? win : loss)，白负同理翻转

// scoreValue（原始输出 × outputScaleMultiplier 后）：
scoreMean  = raw[0] * P.scoreMeanMultiplier
scoreStdev = softplus(raw[1]) * P.scoreStdevMultiplier
scoreMeanSq = scoreMean² + scoreStdev²
lead       = raw[2] * P.leadMultiplier                // v8+
varTimeLeft = softplus(raw[3]) * P.varianceTimeMultiplier   // v8+
shorttermWinlossError = sqrt(softplus(raw[4]*0.5)² * P.shorttermValueErrorMultiplier)  // v14+ 公式
                        v10~13: sqrt(softplus(raw[4]) * mult)；v8/9 无此输出
shorttermScoreError   同上用 raw[5]（humanv0 的 mult 文件值=150）
scoreMean/scoreMeanSq/lead 还要乘 (1 - noResultProb)

// ownership：
whiteOwner[pos] = tanh(raw[pos] * P.outputScaleMultiplier) * (行棋方==白 ? +1 : -1)

softplus(x) = log(1 + e^x)
```

注意：**scorebelief 没有权重**。modelversion.cpp 注释里 v4 的 "scorebelief head"
只存在于训练侧；导出的 .bin.gz 只含 scoreMean/scoreStdev 输出，比分分布由引擎
（`cpp/search/distributiontable.cpp`）从这两个矩解析重建。解析器在三个完整文件上
逐字节对账通过，文件中不存在额外层。

---

## 11. 输入特征平面完整列表

出处：`cpp/neuralnet/nninputs.cpp:2326-2771`（fillRowV7）、`:1888-2319`（fillRowV6），
`nninputs.h:92-105`；v1.7.0 nninputs.cpp 双源验证。视角均为**行棋方 (pla)**，opp=对方。

### 11.1 空间平面（V6 与 V7 完全相同，共 22 个；值非 0 即 1）

| # | 含义 |
|---|---|
| 0 | 该点在棋盘上（掩码平面，padding 区恒 0） |
| 1 | 行棋方的棋子 |
| 2 | 对方的棋子 |
| 3 | 该棋子所在链气数 = 1 |
| 4 | 气数 = 2 |
| 5 | 气数 = 3 |
| 6 | 禁着点：normal phase = 简单 ko 点 ∪ superko 禁点；encore = superko 禁点 |
| 7 | encore 中的 koRecapBlocked（二次劫提禁点/pass-for-ko 相关） |
| 8 | 保留未用（V3~V5 曾用） |
| 9~13 | 最近 5 步着点（prev1=对方最后一手 … prev5），**过一手则由全局平面标记（见下）** |
| 14 | 当前局面：被征子（inescapable ladder）死的棋子所在点（1 或 2 气被征） |
| 15 | 上一手前局面（getRecentBoard(1)）的被征子点 |
| 16 | 上两手前局面（getRecentBoard(2)）的被征子点 |
| 17 | 使对方 2 气被征子成立的"working moves"（对 opp 的 >1 气 ladder 生效） |
| 18 | 当前行棋方 territory（area 特征；规则/阶段条件见源码，见下） |
| 19 | 对方 territory |
| 20 | 第二 encore 开始时该点是行棋方棋子（encorePhase≥2） |
| 21 | 同上，对方棋子 |

历史平面 9~13 的细节：只在"最后一手是对方"时开始填 9（交替回溯），某步为 pass 时
改置全局平面 0~4 对应位为 1；游戏结束/pass 会结束时最多保留 1 步甚至 0 步历史
（`nninputs.cpp:2502-2586`）。territory 特征的开关规则（area/territory、tax、
encore 阶段）在 `nninputs.cpp:2411-2463`——Rust 实现若只做中国规则/数目规则推理，
也要照抄该分支，因为它同时参与 `finalPhaseAndGameEndWouldNotBeWin` 判定。

ladder 特征定义（`nninputs.cpp:816-865` iterLadders）：对每块 1 气或 2 气的链，
1 气：`searchIsLadderCaptured(loc, true)`（逃不掉=被征）；
2 气：`searchIsLadderCapturedAttackerFirst2Libs`（攻方先手时被征），被征时对链上
每颗子置位，2 气的 opp 被征链额外给出 working moves。

### 11.2 全局平面

**V7（modelVersion ≥ 8，共 19 个）**：

| # | 含义 | 值 |
|---|---|---|
| 0~4 | 最近 5 手（prev1..prev5）是否为 pass | 0/1 |
| 5 | selfKomi / 20（selfKomi 先截断到 ±(boardArea+20)） | float |
| 6 | ko 规则 ∈ {positional, spight, situational} 时置 1（simple 为 0） | 0/1 |
| 7 | positional/spight: +0.5；situational: -0.5；simple: 0 | float |
| 8 | 多子自杀合法 | 0/1 |
| 9 | 数子/数目规则：territory 时 1 | 0/1 |
| 10 | tax=seki 或 all 时 1 | 0/1 |
| 11 | tax=all 时 1 | 0/1 |
| 12 | encorePhase ≥ 1 | 0/1 |
| 13 | encorePhase ≥ 2 | 0/1 |
| 14 | 此时 pass 会结束当前 phase | 0/1 |
| 15 | playoutDoublingAdvantage ≠ 0 时 1 | 0/1 |
| 16 | 0.5 × playoutDoublingAdvantage | float |
| 17 | button go：hist.scoringState.hasButton | 0/1 |
| 18 | komi 奇偶三角波（见下） | float |

**V6（modelVersion 7，共 16 个）**：0~14 与 V7 相同（其中 [5] 截断半径是
boardArea+1 而非 +20），[15] = 奇偶三角波（即 V7 的 [18]）。没有 pda/button 通道。

三角波（`nninputs.cpp:2736-2768`）：只在 area 规则或 encorePhase≥2 时计算。
```
komiFloor = (boardArea 偶数) ? 2*floor(selfKomi/2) : 2*floor((selfKomi-1)/2)+1
delta = clamp(selfKomi - komiFloor, 0, 2)
wave  = delta<0.5 ? delta : (delta<1.5 ? 1.0-delta : delta-2.0)
```

selfKomi 定义：白方视角 komi 经 `currentSelfKomi`（含 0.5 平局抖动修正）后转到
行棋方视角（白: +komi, 黑: -komi）。精确复刻需要 `BoardHistory::currentSelfKomi`
（`cpp/game/boardhistory.cpp`）；对整型 komi 的 ±0.5 抖动规则见
`nninputs.h:255-283` ScoreValue 注释——Rust 端最简做法：调用方直接给 float selfKomi。

### 11.3 SGF 元数据通道（仅 metaEncoderVersion=1，即 humanv0；共 192 个）

出处：`cpp/neuralnet/sgfmetadata.cpp:135-216` `fillMetadataRow`。
视角 = 行棋方（pla/opp 按行棋方翻转）：

| # | 含义 |
|---|---|
| 0 | 行棋方是人类 |
| 1 | 对方是人类 |
| 2 | 行棋方无段位（KGS "-"） |
| 3 | 对方无段位 |
| 4 | 行棋方段位未知 |
| 5 | 对方段位未知 |
| 6~39 | 行棋方 inverse rank 的前 N 位填 1（见下，34 槽） |
| 40~73 | 对方 inverse rank（34 槽） |
| 74 | 对局 rated 性：unknown=0.5，unrated=1，rated=0 |
| 75~81 | 时间制 one-hot：unknown/none/absolute/simple/byoYomi/canadian/fischer（恰一个 1） |
| 82 | 0.4*(ln(mainTime+60)-6.5)，mainTime 截断 [0, 3*86400] |
| 83 | 0.3*(ln(periodTime+1)-3)，截断 [0, 86400] |
| 84 | 0.5*(ln(byoYomiPeriods+2)-1.5)，截断 [0,50] |
| 85 | 0.25*(ln(canadianMoves+2)-1.5)，截断 [0,50] |
| 86 | 0.5*ln(boardArea/361) |
| 87~150 | 日期特征 32 对 (cos,sin)：period 从 7 天起，每步 ×80000^(1/31) |
| 151~166 | 来源 one-hot（151=OGS,152=KGS,153=FOX,154=TYGEM,155=GOGOD,156=GO4GO，其余保留 0） |
| 167~191 | 全 0（保留） |

inverse rank（`sgfmetadata.cpp:13,292-323`）：9d=1, 8d=2, … 1d=9, 1k=10, 2k=11, … 20k=29，
未标=0；填法是**前 min(invRank,34) 个槽置 1**（不是 one-hot）。

**humanSLProfile → 元数据**（`sgfmetadata.cpp:218-340` `getProfile`），
humanv0 推理时必须提供（全零行 = 未初始化，C++ 直接 fatalError）：

- `rank_<R>` / `preaz_<R>`（可 `rank_1k_5k` 双方不同）：R∈{9d..1d, 1k..20k}。
  生成 profile：双方 human、rank=inverse、byoYomi、mainTime=1200、period=30、
  byoYomiPeriods=5、KGS 来源；`preaz` 日期=2016-09-01，`rank` 日期=2020-03-01。
- `proyear_<YYYY>`：1800~2020 → 历史 pro（GOGOD，inverseRank=1，tc unknown）；
  2021~2023 → 现代 pro（GO4GO）。

例：`preaz_12k` → makeBasicRankProfile(22, 22, preAZ=true)。

---

## 12. 读取顺序总伪代码（Rust 加载器骨架）

```
fn load(path) -> Model:
    bytes = gunzip(read(path))                 // 标准 gzip
    t = Tokenizer(bytes)

    m.name            = t.token()
    m.version         = t.int()
    m.numInC          = t.int()
    m.numInGC         = t.int()
    if m.version >= 13 { m.pp = 7×t.float() } else { m.pp = DEFAULTS }
    m.metaVer = 0
    if m.version >= 15 {
        m.metaVer = t.int()
        t.int(); t.int()                       // 两个 prefer 标志
        5 × assert(t.int() == 0)
    }

    // trunk
    assert(t.token() == "trunk")
    nBlocks=t.int(); C=t.int(); M=t.int(); R=t.int(); _dilated=t.int(); G=t.int()
    if m.version >= 15 { trunkNorm=t.int(); 5 × assert(t.int()==0) }
    conv   = read_conv(t)                      // assert(conv.oc==C, conv.ic==m.numInC)
    gmul   = read_matmul(t)                    // assert(gmul.ic==m.numInGC, gmul.oc==C)
    meta   = if m.metaVer>0 { read_meta_encoder(t) } else { None }   // §4.1
    blocks = [ read_block(t, m.version) for _ in 0..nBlocks ]        // §5
    tipBN  = read_bn(t); tipAct = read_act(t, m.version)             // v17 且 trunkNorm==1 时改为 RMSNorm

    // policy head
    _ = t.token()                              // 名字
    policyOut = match m.version { >=17 => t.int()+3×assert0, 16=>4, >=12=>2, _=>1 }
    p1=read_conv; g1=read_conv; g1bn=read_bn; g1act=read_act; gbm=read_matmul
    p1bn=read_bn; p1act=read_act; p2=read_conv; passm=read_matmul
    if m.version >= 15 { passb=read_matbias; passact=read_act; passm2=read_matmul }

    // value head
    _ = t.token()
    if m.version >= 17 { 3 × assert(t.int()==0) }
    v1=read_conv; v1bn=read_bn; v1act=read_act; v2=read_matmul; v2b=read_matbias
    v2act=read_act; v3=read_matmul; v3b=read_matbias
    sv3=read_matmul; sv3b=read_matbias; own=read_conv
    // 校验 sv3.oc: v7→2, v8→4, v9+→6；v3.oc==3；own.oc==1
```

`read_conv/read_bn/read_act/read_matmul/read_matbias` 见 §3；`read_block` 见 §5。
所有校验断言来自 `desc.cpp` 各构造函数中的 throw 检查，建议照抄（能防解析错位
扩散成离谱权重）。

---

## 13. 来源索引

主源（master，2026-12 版本树）：
- `cpp/neuralnet/desc.h` — 全部层/结构体定义（含形状约束）
- `cpp/neuralnet/desc.cpp` — **所有**序列化读取逻辑：
  `readFloats`(:47-99)、Conv(:119-173)、BN(:226-272)、Act(:400-421)、MatMul(:469-502)、
  MatBias(:541-558)、ResBlock(:589-616)、GPoolBlock(:675-725)、Nested(:806-841)、
  `parseResidualBlockStack`(:1482-1600)、SGFMetaEncoder(:1609-1646)、
  Trunk(:1707-1806)、PolicyHead(:2089-2193)、ValueHead(:2280-2376)、
  `ModelPostProcessParams` 默认值(:2450-2459)、ModelDesc(:2501-2683)、
  `loadFromFileMaybeGZipped`(:2905-2971)
- `cpp/neuralnet/modelversion.h/.cpp` — 版本号→特征数映射与版本注释
- `cpp/neuralnet/activations.h` — 激活常量与公式
- `cpp/neuralnet/nninputs.h` — 特征数量常量、NNOutput、对称性位定义
- `cpp/neuralnet/nninputs.cpp` — `fillRowV6`(:1888)、`fillRowV7`(:2326)、
  `iterLadders`(:816)
- `cpp/neuralnet/sgfmetadata.h/.cpp` — 192 元数据通道布局(:135-216)与
  humanSLProfile 映射(:218-340)
- `cpp/neuralnet/eigenbackend.cpp` — 参考前向实现：
  `poolRowsGPool`(:153)、`poolRowsValueHead`(:190)、BN(:579-648)、Act(:652-695)、
  MatMul/MatBias(:699-755)、ResBlock(:962)、GPoolBlock(:1009)、
  Nested(:1125)、SGFMetaEncoder(:1633)、Trunk(:1683)、PolicyHead(:1770)、
  ValueHead(:1859)、`getOutput`(:2270)
- `cpp/neuralnet/nneval.cpp` — 输出后处理(:1268-1576)
- `docs/NetworkArchitectures.md` — 各尺寸网络的块类型/头宽度/激活总表
  （b18c384nbt: P/G/V/W=48/48/48*/128、M=192、5 个 gpool、Mish；
  \*训练出的 uec V=48，humanv0 与现行配置 V=96，均实测吻合）

历史源（交叉验证 v7/v8 分支）：
- tag `v1.7.0` `cpp/neuralnet/desc.cpp` — ModelDesc(:977)、Trunk(:526，含
  `dilated_block` 与 mid==regular+dilated 约束)、PolicyHead(:773)、ValueHead(:859)
- tag `v1.15.0` `cpp/neuralnet/desc.h` — 确认 humanv0 发布时代即无独立 humanSL
  头，元数据编码器已在

实测验证（本报告新做，可作为回归测试向量）：
- 完整下载并逐字节解析成功：
  - `b18c384nbt-humanv0.bin.gz`（GitHub release v1.15.0 资产，99,066,230 字节）
  - `kata1-b18c384nbt-uec.bin.gz`（katagotraining.org，97,610,638 字节）
  - `kata1-b20c256x2-s2430231552-d525879064.bin.gz`（g170 v8，87,357,603 字节）
  三者解析消费长度 = 解压长度 - 1（末尾单个换行），所有形状断言通过。
- 头部采样验证版本号：b40c256/b60c320=10、b28c512nbt=15、v16=16、tf3=17。

---

## 14. 不确定点清单

1. **`dilated_block` 在真实 v7/v8 文件中的出现率**：仅 v1.7.0 源码支持该块类型
   （单一出处）；master 已删除。实测的 g170 b20c256x2 不含此块。若需支持 2020 年
   早期（run1）v7/v8 文件，建议实现；只针对 g170 + b18c384nbt 系列则可省略。
2. **v7 文件未实测**：没有找到任何 modelVersion=7 的现存下载源（run1 早期网络已
   从 katagotraining.org 下架）。v7 的格式分支（无 postProcess、无激活 token、
   sv3=2、V6 特征 16 全局平面）来自 master+v1.7.0 双源代码验证，但缺文件级验证。
3. **`currentSelfKomi` 的精确平局抖动**：全局特征 [5] 与三角波依赖
   `BoardHistory::currentSelfKomi`（整型 komi ±0.5 抖动），本文未展开其源码
   （`cpp/game/boardhistory.cpp`）。若你的输入由外部引擎生成则无影响；自行实现
   特征填充时需要补读。
4. **territory/area 特征的规则分支**（空间 18/19 平面）：`calculateArea` /
   `calculateIndependentLifeArea`（`cpp/game/board.cpp`）的围空判定算法本文未展开；
   只做棋盘推理（不训练）通常影响有限，但严格复刻需读 board.cpp。
5. **modelVersion 6**：用户提过 6/7/8 差异。v6=V5 特征（13 空间+12 全局）、
   sv3=2、其余读取顺序与 v7 相同（分支只有 `>=` 比较，v6/v7 同路径）。本文未
   详细展开 V5 特征平面含义（如需要见 `nninputs.cpp:1685` fillRowV5）。
6. **transformer/RMSNorm（v17）与 v16 的 4 通道 policy**：仅概要提及，未展开
   （不在用户目标范围内；tf3 网络需要时再查 `desc.cpp:1148-1478` 与
   `eigenbackend.cpp:1178+`）。
7. **gzip 流的多成员**：C++ 用 zlib `uncompressAndLoadFileIntoString` 一次解压
   全部；未验证文件是否可能是多成员 gzip（实测三个文件都是单成员）。Rust 用
   flate2/miniz 风格的"解压到流结束"即可，遇到多成员可循环。
8. **`b18c384nbt-humanv0.bin.gz` 的 mtime 为 2024-05-18**（v1.15.0 发布是
   2023-12）：推断 release 资产后来被 v15 格式重新导出替换过。极旧的 humanv0
   副本（若存在于第三方镜像）理论上可能是 v14 格式（无 metaEncoderVersion 槽
   位）——未证实，仅提示。若加载旧副本失败，先打印 modelVersion 判断。
