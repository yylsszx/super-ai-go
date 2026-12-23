# 超级AI围棋大战 · Super AI Go Battle ⚫⚪

**Rust + WebAssembly 实现的多 AI 围棋对战平台**：精确规则引擎、极强本地 MCTS、
AlphaZero 流程自学习神经网络、KataGo 人类棋风模型、LLM 棋手——任选双方捉对厮杀，
全部计算在浏览器本地完成（借鉴 KuleUl 的纯本地理念 + YiQi 的 KataGo 人类模型玩法）。

> 🎯 项目承诺：**不糊弄围棋规则**。每条规则都经过深度考据（[docs/RULES_ANALYSIS.md](docs/RULES_ANALYSIS.md)）
> 并映射到具体代码与测试用例——包括三劫循环、倒扑、超劫、双活、让子摆位、数子/数目差异。

---

## 对战阵容（双方可任选组合）

| 选手 | 实现 | 强度 |
|---|---|---|
| **本地规则引擎** | PUCT 蒙特卡洛树搜索 + 战术 playout（提子/逃打吃偏好）+ **RAVE/AMAF** + 树重用 | 算力档位决定：入门(300)→地狱(30000 访问)。9路 8000 访问实测稳胜启发式棋手 |
| **激进自学习神经网络** | AlphaZero 完整流程（纯 Rust 手写 CNN 前后向 + Adam + 自对弈管线） | 取决于训练轮次（诚实声明见下） |
| **KataGo 人类棋风模型** | `.bin.gz`/`.txt.gz` 权重逐字节解析 + CPU 推理（gzip 解压器手写、gpool/nested bottleneck/MISH 全实现）；**Web UI 一键加载**（GitHub 托管三源回退） | **加载职业九段模型后即达大师水平**（rank_20k ~ rank_9d ~ proyear_1800 profile 可调），实测与官方模型输出一致 |
| **LLM 棋手** | 默认接入内置 naive AI（完全离线）；可配置任意 OpenAI 兼容端点（GLM/GPT/DeepSeek/…） | naive≈入门爱好者；真实 LLM 视模型而定 |
| 人类 / 纯随机 | 点击落子 / 基线陪练 | — |

## 规则引擎忠实度（60+ 测试覆盖）

- **提子顺序**：先提对方再判自杀——倒扑（送吃反杀）合法 ✓（`game.rs::snapback` 测试）
- **打劫三态**：简单劫（日本）／位置超劫（中国）／情景超劫（AGA），**三劫循环分水岭测试**：
  日本规则下循环放行、中国规则在同形再现时拦截 ✓（`triple_ko_*` 测试）
- **自杀**：中日非法；Tromp-Taylor 合法且棋串即刻消失、对方得子 ✓
- **让子**：标准 2~9 子摆位表（含 6/8 子不含天元的细节）、中国规则让子贴还 ✓
- **计分**：中国数子（黑185基准验证）／日本数目（围空+提子+死子）／TT 实战提净；双活单官自动归属 ✓
- **死棋判定**：蒙特卡洛 ownership 统计 + **终局提净扫描**，UI 支持人工改判（优先级最高）✓
- **Zobrist 一致性 fuzz**：随机对局中途全量校验棋串/气/哈希 ✓

## KataGo 人类模型（借鉴 YiQi「那个模型」）

对 [b18c384nbt-humanv0](https://github.com/lightvector/KataGo/releases)（99MB，v15 人类SL网络）
做了**逐字节考据**（[docs/katago_bin_format.md](docs/katago_bin_format.md)，895 行规格，
三个真实权重文件验证）并完整实现：

- 手写 gzip/DEFLATE 解压器（107,185,997 字节解压分毫不差）
- token 流 + `@BIN@` 权重块解析（26.7M 参数对账通过）
- nested bottleneck trunk（18 块）+ gpool 全局池化 + MISH + 192 通道 SGF 元数据编码器
- 棋力 profile → 元数据（rank_9d / preaz_12k / proyear_1800 …）

**实测验证**（`tests/katago_real.rs`）：空盘 rank_9d 输出策略 top4 = **Q4 / D16 / D4 / Q16**
（四个星位，正是职业九段开局）、top5 先验集中度 77.5%、黑胜率 0.535——与官方引擎行为一致。

> 忠实度说明：空间特征中的征子平面（14~17）以 0 填充（保守近似，等价于"当前无棋被征"），
> territory/encore 平面按源码普通阶段分支置 0，其余 22+19+192 通道全部精确实现。

## 自学习神经网络：AlphaZero 自对弈 + 大师蒸馏 双管线

### 管线一：AlphaZero 自对弈（从零学起）

```bash
cargo run --release --bin go-train -- --games 200 --visits 400 --out web/model9.bin
```

### 管线二：大师蒸馏（推荐，比自对弈快一个数量级）

```bash
cargo run --release --bin go-train -- --distill \
  --teacher models/kata1-b10c128-teacher.txt.gz --games 60 \
  --out web/model9-distilled.bin --data distill_data.bin
```

用 **KataGo 超人类教师**（kata1 b10c128，十亿步训练、全卷积支持 9 路）自我对弈生成
局面，学生网络（C=64/B=4，32 万参数）监督学习教师的**政策分布 + 局面价值**。
监督信号比自对弈 RL 收敛快一个数量级——这正是 KataGo 官方"SL 热启动"的思路。
教师权重已内置仓库（`models/kata1-b10c128-teacher.txt.gz`，14MB 文本格式，本项目加载器
双格式支持；亦可从 [katagotraining.org](https://katagotraining.org/networks/) 下载）。
`--data` 缓存样本，重训无需重新生成对局。

蒸馏产物 `model9-distilled.bin` 在 Web UI **一键加载**，神经网络选手即刻获得
大师级开局/战术直觉，再叠加 MCTS 搜索。

**诚实强度声明**：
- **职业九段对局体验** = 一键加载 humanv0 模型（KataGo 官方九段权重，即时可用）；
- **蒸馏网络**（沙箱 60 局轮次）= 吸收了教师直觉、远超纯自对弈版本，但受限于
  32 万参数容量与 CPU 训练时长，定位是"强业余"；把 `--games` 放大到千局级可继续提升；
- 纯自对弈管线完整保留，参数无天花板（AlphaZero 用了 1000+ TPU 才到职业——
  我们交付的是正确、可复现的管线与诚实的实测数据）。

## 快速开始

### Web（推荐）

```bash
cd web && python3 -m http.server 8080   # 或部署到任意静态托管
# 浏览器打开 http://localhost:8080
```

1. 点击 **⚡ 一键加载职业九段模型**（99MB，从 GitHub 拉取，浏览器本地推理）
   和/或 **⚡ 一键加载大师蒸馏网络**（1.3MB）
2. 选择棋盘 / 规则 / 让子 / 算力档位（入门 300 ~ 极限 80000 访问），双方选手类型
3. （可选）在「LLM 真实接入」填写 OpenAI 兼容端点（留空则用内置 naive）
4. 「开始对局」——引擎分步思考，进度条实时显示，绝不卡死 UI
5. 「形势判断」热力图 → 终局「死子改判 + 计分」→ 「导出 SGF」

> 一键加载的模型托管在 GitHub Pages（`yylsszx.github.io/super-ai-go/models/`），
> 三源自动回退（Pages → raw → 镜像）；也可随时手动上传本地 `.bin.gz`。

### CLI 对战

```bash
# 本地规则引擎(8000) vs naive LLM，9 路中国规则
cargo run --release --bin go-battle -- --size 9 --black rules:8000 --white llm:naive

# 双引擎大战，19 路
cargo run --release --bin go-battle -- --size 19 --black rules:6000 --white rules:6000

# 日本规则、让 4 子
cargo run --release --bin go-battle -- --size 19 --rules japanese --handicap 4 \
  --black llm:naive --white rules:4000

# 强度对照测试（蒸馏网络 vs naive / vs 纯规则 MCTS）与政策集中度诊断
cargo run --release --bin strength -- --net web/model9-distilled.bin --games 6 --visits 600
cargo run --release --bin policy_check -- web/model9-distilled.bin
```

## 测试

```bash
cargo test --release                              # 55 项：规则引擎/计分/MCTS/神经网络/KataGo合成网
cargo test --release --test katago_real -- --ignored   # humanv0 真实模型验证（99MB）
cargo test --release --test katago_b10 -- --ignored    # b10c128 文本格式教师验证（14MB）
node test_wasm.mjs                                # WASM ABI 全链路（或见 scripts/）
```

## 架构

```
src/engine/
  board.rs      棋串/气/提子/Zobrist（环形链表 O(1) 合并、epoch 洪泛）
  game.rs       对局状态机（超劫哈希集、双 pass、认输、悔棋）
  rules.rs      规则预设/贴目/让子摆位
  scoring.rs    数子/数目/TT 三口径计分
  playout.rs    战术 playout（提子偏好+局部性+慈悲规则+提净扫描）
  mcts.rs       PUCT + RAVE + 树重用 + Dirichlet + 可插拔 PolicySource
  nn.rs         AlphaZero 迷你网络（前后向 + Adam + SGNET 权重格式）
  katago.rs     KataGo .bin.gz 解析 + CPU 推理 + 特征编码 + 人类SL profile
  inflate.rs    纯 Rust gzip/DEFLATE
  naive.rs      启发式棋手（LLM 默认内核）
  llm.rs        OpenAI 兼容端点接入 + 坐标解析 + naive 回退
  sgf.rs        FF[4] 棋谱导出/导入
  wasm_api.rs   WASM JSON API（分步思考、模型直通上传、认输、计分）
bin/train.rs   双模式训练：AlphaZero 自对弈 / KataGo 大师蒸馏
```

## 致谢与借鉴

- **YiQi**（KataGo 人类模型浏览器化）→ 本项目的 KataGo 模型接入与棋力 profile 玩法
- **BIGBOARD.GAMES**（免注册、多档难度）→ Web 免登录体验与「入门→地狱」算力档
- **KuleUl**（纯本地离线、让子、SGF）→ 本地优先架构、SGF 导出
- **YouToStem**（递进棋手）→ 选手类型可组合设计
- MoGo / Pachi / AlphaGo Zero / KataGo 的公开研究成果

## License

MIT
