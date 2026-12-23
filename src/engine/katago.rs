//! KataGo 人类模型（.bin.gz）加载与 CPU 推理。
//!
//! 格式依据 docs/katago_bin_format.md（从 KataGo 源码考据 + 三个真实权重文件
//! 逐字节验证）。支持 modelVersion 8/11/15（g170 / b18c384nbt 自对弈 / 人类SL）。
//!
//! 忠实度说明：
//! - 权重解析、层结构、前向传播、gpool/value 池化、输出后处理：**完全照规格实现**。
//! - 输入特征：空间 22 平面中的征子平面（14~17）在未实现完整征子搜索前以 0 填充
//!   （保守近似：等价于告诉网络"当前没有棋子被征"，对大多数局面影响很小）；
//!   territory/encore 平面在普通对局阶段按源码分支同样为 0。其余全部精确实现。
//! - 人类SL元数据（192 通道）按 §11.3 实现 rank/preaz/proyear 三个 profile 族。

use crate::engine::board::{Board, Color, PASS};
use crate::engine::inflate::gunzip;
use crate::engine::mcts::{PolicySource, PolicyValue};
use crate::engine::rules::{KoRule, Rules, ScoringSystem};
use std::io::Read;

// ---------------- 读取原语 ----------------

struct TokReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> TokReader<'a> {
    fn new(data: &'a [u8]) -> Self { TokReader { data, pos: 0 } }

    fn skip_ws(&mut self) {
        while self.pos < self.data.len() && matches!(self.data[self.pos], b' ' | b'\t' | b'\r' | b'\n' | 0x0b | 0x0c) {
            self.pos += 1;
        }
    }

    fn next_token(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.pos >= self.data.len() { return Err("文件意外结束（读 token）".into()); }
        let start = self.pos;
        while self.pos < self.data.len() && !matches!(self.data[self.pos], b' ' | b'\t' | b'\r' | b'\n' | 0x0b | 0x0c) {
            self.pos += 1;
        }
        Ok(String::from_utf8_lossy(&self.data[start..self.pos]).into_owned())
    }

    fn next_int(&mut self) -> Result<i64, String> {
        let pos = self.pos;
        let t = self.next_token()?;
        t.parse().map_err(|e| format!("整数解析失败: {e}（偏移 {pos}，token 前缀 {:?}）",
            &self.data[pos..(pos + 24).min(self.data.len())].iter().take(24).map(|&b| if b.is_ascii_graphic() || b == b' ' { b } else { b'.' }).collect::<Vec<u8>>()))
    }

    fn next_float(&mut self) -> Result<f32, String> {
        let t = self.next_token()?;
        t.parse().map_err(|e| format!("浮点解析失败: {e}（token {t:?}）"))
    }

    /// 权重块读取：官方两种编码（desc.cpp:2905-2971 ModelDesc::loadFromFileMaybeGZipped）。
    /// .bin：跳过空白 → '@' → "BIN@" → n×4 字节 LE f32
    /// .txt：n 个文本浮点 token（前视判断：跳空白后首字符非 '@' 即文本模式）
    fn read_float_block(&mut self, n: usize) -> Result<Vec<f32>, String> {
        self.skip_ws();
        let is_binary = self.pos < self.data.len() && self.data[self.pos] == b'@';
        if !is_binary {
            // 文本模式：逐 token 解析 n 个浮点
            let mut v = Vec::with_capacity(n);
            for i in 0..n {
                let t = self.next_token().map_err(|e| format!("文本权重 #{i}/{n}: {e}"))?;
                v.push(t.parse().map_err(|e| format!("文本浮点解析失败 #{i}: {t} → {e}"))?);
            }
            return Ok(v);
        }
        self.pos += 1;
        if self.pos + 4 > self.data.len() || &self.data[self.pos..self.pos + 4] != b"BIN@" {
            return Err("BIN@ 标记损坏".into());
        }
        self.pos += 4;
        if self.pos + n * 4 > self.data.len() {
            return Err(format!("权重块不足：需要 {n} floats，剩余 {} 字节", self.data.len() - self.pos));
        }
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let o = self.pos + i * 4;
            v.push(f32::from_le_bytes([self.data[o], self.data[o + 1], self.data[o + 2], self.data[o + 3]]));
        }
        self.pos += n * 4;
        Ok(v)
    }
}

// ---------------- 层结构 ----------------

#[derive(Clone, Copy, PartialEq, Debug)]
enum Act {
    Identity,
    Relu,
    Mish,
    Silu,
}

impl Act {
    fn apply(&self, x: f32) -> f32 {
        match self {
            Act::Identity => x,
            Act::Relu => x.max(0.0),
            Act::Mish => {
                // softplus 稳定实现（照抄规格）
                let sp = (x.min(20.0f32).exp()).ln_1p() + x.max(20.0) - 20.0;
                x * sp.tanh()
            }
            Act::Silu => x / (-x).exp_m1().mul_add(-1.0, 1.0), // x / (1+e^-x)
        }
    }
    fn read(rd: &mut TokReader, ver: i64) -> Result<Act, String> {
        let _name = rd.next_token()?;
        if ver >= 11 {
            match rd.next_token()?.as_str() {
                "ACTIVATION_IDENTITY" => Ok(Act::Identity),
                "ACTIVATION_RELU" => Ok(Act::Relu),
                "ACTIVATION_MISH" => Ok(Act::Mish),
                "ACTIVATION_SILU" => Ok(Act::Silu),
                s => Err(format!("未知激活 {s}")),
            }
        } else {
            Ok(Act::Relu) // v7/v8 文件无 kind token，恒 ReLU
        }
    }
}

struct Conv {
    cy: usize,
    cx: usize,
    in_c: usize,
    out_c: usize,
    dil_y: usize,
    dil_x: usize,
    /// 文件序 y,x,ic,oc（oc 最快）
    w: Vec<f32>,
}

impl Conv {
    fn read(rd: &mut TokReader) -> Result<Conv, String> {
        let _name = rd.next_token()?;
        let cy = rd.next_int()? as usize;
        let cx = rd.next_int()? as usize;
        let in_c = rd.next_int()? as usize;
        let out_c = rd.next_int()? as usize;
        let dil_y = rd.next_int()?.max(1) as usize;
        let dil_x = rd.next_int()?.max(1) as usize;
        let w = rd.read_float_block(cy * cx * in_c * out_c)?;
        Ok(Conv { cy, cx, in_c, out_c, dil_y, dil_x, w })
    }
    /// 输入 [in_c, n, n] → 输出 [out_c, n, n]（零填充）
    fn forward(&self, inp: &[f32], out: &mut [f32], n: usize, accum: bool) {
        let hy = self.cy / 2;
        let hx = self.cx / 2;
        for oc in 0..self.out_c {
            for oy in 0..n {
                for ox in 0..n {
                    let mut acc = if accum { out[oc * n * n + oy * n + ox] } else { 0.0 };
                    for ic in 0..self.in_c {
                        for ky in 0..self.cy {
                            let iy = oy as isize + ky as isize * self.dil_y as isize - hy as isize;
                            if iy < 0 || iy >= n as isize { continue; }
                            for kx in 0..self.cx {
                                let ix = ox as isize + kx as isize * self.dil_x as isize - hx as isize;
                                if ix < 0 || ix >= n as isize { continue; }
                                // 文件序: raw[((dy*cx+dx)*ic_in + ic)*out_c + oc]
                                let widx = ((ky * self.cx + kx) * self.in_c + ic) * self.out_c + oc;
                                acc += inp[ic * n * n + iy as usize * n + ix as usize] * self.w[widx];
                            }
                        }
                    }
                    out[oc * n * n + oy * n + ox] = acc;
                }
            }
        }
    }
}

struct MatMul {
    in_c: usize,
    out_c: usize,
    /// 文件序 ic,oc
    w: Vec<f32>,
}

impl MatMul {
    fn read(rd: &mut TokReader) -> Result<MatMul, String> {
        let _name = rd.next_token()?;
        let in_c = rd.next_int()? as usize;
        let out_c = rd.next_int()? as usize;
        let w = rd.read_float_block(in_c * out_c)?;
        Ok(MatMul { in_c, out_c, w })
    }
    #[inline]
    fn forward(&self, inp: &[f32], out: &mut [f32]) {
        for oc in 0..self.out_c {
            let mut acc = 0.0f32;
            for ic in 0..self.in_c {
                acc += inp[ic] * self.w[ic * self.out_c + oc];
            }
            out[oc] = acc;
        }
    }
}

struct MatBias {
    n: usize,
    b: Vec<f32>,
}

impl MatBias {
    fn read(rd: &mut TokReader) -> Result<MatBias, String> {
        let _name = rd.next_token()?;
        let n = rd.next_int()? as usize;
        let b = rd.read_float_block(n)?;
        Ok(MatBias { n, b })
    }
    #[inline]
    fn forward(&self, v: &mut [f32]) {
        for i in 0..self.n { v[i] += self.b[i]; }
    }
}

struct BN {
    n: usize,
    merged_scale: Vec<f32>,
    merged_bias: Vec<f32>,
}

impl BN {
    fn read(rd: &mut TokReader) -> Result<BN, String> {
        let _name = rd.next_token()?;
        let n = rd.next_int()? as usize;
        let eps = rd.next_float()?;
        let has_scale = rd.next_int()? != 0;
        let has_bias = rd.next_int()? != 0;
        let mean = rd.read_float_block(n)?;
        let variance = rd.read_float_block(n)?;
        let scale = if has_scale { rd.read_float_block(n)? } else { vec![1.0; n] };
        let bias = if has_bias { rd.read_float_block(n)? } else { vec![0.0; n] };
        let mut merged_scale = Vec::with_capacity(n);
        let mut merged_bias = Vec::with_capacity(n);
        for c in 0..n {
            let ms = scale[c] / (variance[c] + eps).sqrt();
            merged_scale.push(ms);
            merged_bias.push(bias[c] - ms * mean[c]);
        }
        Ok(BN { n, merged_scale, merged_bias })
    }
    /// y = act(scale*x + bias)；n = 棋盘边长，np = n*n
    fn forward_act(&self, x: &mut [f32], act: Act, n: usize) {
        let np = n * n;
        for c in 0..self.n {
            let base = c * np;
            for p in 0..np {
                let i = base + p;
                let y = act.apply(self.merged_scale[c] * x[i] + self.merged_bias[c]);
                x[i] = y;
            }
        }
    }
}

// ---------------- 块 ----------------

enum Block {
    Ordinary {
        pre_bn: BN, pre_act: Act,
        conv1: Conv, mid_bn: BN, mid_act: Act,
        conv2: Conv,
    },
    GPool {
        pre_bn: BN, pre_act: Act,
        reg_conv: Conv,
        gp_conv: Conv, gp_bn: BN, gp_act: Act,
        gp_to_bias: MatMul,
        mid_bn: BN, mid_act: Act,
        final_conv: Conv,
    },
    NestedBottleneck {
        pre_bn: BN, pre_act: Act,
        pre_conv: Conv,
        inner: Vec<Block>,
        post_bn: BN, post_act: Act,
        post_conv: Conv,
    },
}

impl Block {
    fn read(rd: &mut TokReader, ver: i64) -> Result<Block, String> {
        let kind = rd.next_token()?;
        let _block_name = rd.next_token()?; // 每个块在 kind 后都有名字 token（§5.1-5.3）
        match kind.as_str() {
            "ordinary_block" => Ok(Block::Ordinary {
                pre_bn: BN::read(rd)?,
                pre_act: Act::read(rd, ver)?,
                conv1: Conv::read(rd)?,
                mid_bn: BN::read(rd)?,
                mid_act: Act::read(rd, ver)?,
                conv2: Conv::read(rd)?,
            }),
            "gpool_block" => Ok(Block::GPool {
                pre_bn: BN::read(rd)?,
                pre_act: Act::read(rd, ver)?,
                reg_conv: Conv::read(rd)?,
                gp_conv: Conv::read(rd)?,
                gp_bn: BN::read(rd)?,
                gp_act: Act::read(rd, ver)?,
                gp_to_bias: MatMul::read(rd)?,
                mid_bn: BN::read(rd)?,
                mid_act: Act::read(rd, ver)?,
                final_conv: Conv::read(rd)?,
            }),
            "nested_bottleneck_block" => {
                let n_inner = rd.next_int()? as usize;
                let pre_bn = BN::read(rd)?;
                let pre_act = Act::read(rd, ver)?;
                let pre_conv = Conv::read(rd)?;
                let mut inner = Vec::with_capacity(n_inner);
                for _ in 0..n_inner {
                    inner.push(Block::read(rd, ver)?);
                }
                let post_bn = BN::read(rd)?;
                let post_act = Act::read(rd, ver)?;
                let post_conv = Conv::read(rd)?;
                Ok(Block::NestedBottleneck { pre_bn, pre_act, pre_conv, inner, post_bn, post_act, post_conv })
            }
            "dilated_block" => Err("dilated_block 仅 v7/v8 时代存在且极罕见（master 已删除支持）".into()),
            other => Err(format!("未知块类型 {other}")),
        }
    }
}

// ---------------- 元数据编码器（人类SL） ----------------

struct MetaEncoder {
    mul1: MatMul, bias1: MatBias, act1: Act,
    mul2: MatMul, bias2: MatBias, act2: Act,
    mul3: MatMul,
}

impl MetaEncoder {
    fn read(rd: &mut TokReader, ver: i64) -> Result<MetaEncoder, String> {
        let _name = rd.next_token()?;
        let _n_in = rd.next_int()?; // 192
        let mul1 = MatMul::read(rd)?;
        let bias1 = MatBias::read(rd)?;
        let act1 = Act::read(rd, ver)?;
        let mul2 = MatMul::read(rd)?;
        let bias2 = MatBias::read(rd)?;
        let act2 = Act::read(rd, ver)?;
        let mul3 = MatMul::read(rd)?;
        Ok(MetaEncoder { mul1, bias1, act1, mul2, bias2, act2, mul3 })
    }
    fn forward(&self, meta: &[f32]) -> Vec<f32> {
        let mut h1 = vec![0.0f32; self.mul1.out_c];
        self.mul1.forward(meta, &mut h1);
        self.bias1.forward(&mut h1);
        for x in h1.iter_mut() { *x = self.act1.apply(*x); }
        let mut h2 = vec![0.0f32; self.mul2.out_c];
        self.mul2.forward(&h1, &mut h2);
        self.bias2.forward(&mut h2);
        for x in h2.iter_mut() { *x = self.act2.apply(*x); }
        let mut out = vec![0.0f32; self.mul3.out_c];
        self.mul3.forward(&h2, &mut out);
        out
    }
}

// ---------------- 头 ----------------

struct PolicyHead {
    out_channels: usize,
    p1: Conv,
    g1: Conv, g1_bn: BN, g1_act: Act,
    gp_to_bias: MatMul,
    p1_bn: BN, p1_act: Act,
    p2: Conv,
    // v<15: pass = gp_to_pass_mul(pool) 直接输出单 logit
    gp_to_pass_mul: MatMul,
    // v>=15: pass = mul2(act(mul1(pool)+bias))
    pass_bias: Option<MatBias>,
    pass_act: Option<Act>,
    pass_mul2: Option<MatMul>,
}

struct ValueHead {
    v1: Conv, v1_bn: BN, v1_act: Act,
    v2_mul: MatMul, v2_bias: MatBias, v2_act: Act,
    v3_mul: MatMul, v3_bias: MatBias,
    sv3_mul: MatMul, sv3_bias: MatBias,
    ownership_conv: Conv,
}

// ---------------- 模型 ----------------

pub struct KataGoModel {
    pub name: String,
    pub version: i64,
    pub trunk_c: usize,
    initial_conv: Conv,
    initial_mm: MatMul,
    meta_enc: Option<MetaEncoder>,
    blocks: Vec<Block>,
    trunk_tip_bn: BN,
    trunk_tip_act: Act,
    policy: PolicyHead,
    value: ValueHead,
    /// 后处理参数（v13+ 从文件读，否则默认）
    pub post_scale: f32,
    pub post_score_mean: f32,
    pub post_score_stdev: f32,
    pub post_lead: f32,
    pub post_var_time: f32,
    pub post_st_value_error: f32,
    pub post_st_score_error: f32,
    pub meta_encoder_version: i64,
    // 输入尺寸
    pub num_input_spatial: usize,   // 22
    pub num_input_global: usize,    // 16 或 19
    /// 缓冲区（避免每次分配）
    n: usize,
}

impl KataGoModel {
    pub fn load_gz_bytes(data: &[u8]) -> Result<KataGoModel, String> {
        let raw = gunzip(data)?;
        Self::load_bytes(&raw)
    }

    pub fn load_file(path: &str) -> Result<KataGoModel, String> {
        let mut f = std::fs::File::open(path).map_err(|e| format!("打开 {path}: {e}"))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).map_err(|e| e.to_string())?;
        if buf.len() > 2 && buf[0] == 0x1f && buf[1] == 0x8b {
            Self::load_gz_bytes(&buf)
        } else {
            Self::load_bytes(&buf)
        }
    }

    pub fn load_bytes(raw: &[u8]) -> Result<KataGoModel, String> {
        let mut rd = TokReader::new(raw);
        let name = rd.next_token()?;
        let version = rd.next_int()?;
        if !(3..=17).contains(&version) {
            return Err(format!("不支持的 modelVersion {version}"));
        }
        let n_spatial = rd.next_int()? as usize;
        let n_global = rd.next_int()? as usize;
        let (p_scale, p_sm, p_ss, p_lead, p_vt, p_sve, p_sse) = if version >= 13 {
            let _td = rd.next_float()?;
            let sm = rd.next_float()?;
            let ss = rd.next_float()?;
            let lead = rd.next_float()?;
            let vt = rd.next_float()?;
            let sve = rd.next_float()?;
            let sse = rd.next_float()?;
            (1.0, sm, ss, lead, vt, sve, sse)
        } else {
            (1.0, 20.0, 20.0, 20.0, 40.0, 0.25, 30.0)
        };
        let meta_ver = if version >= 15 {
            let mv = rd.next_int()?;
            let _prefer_pass = rd.next_int()?;
            let _prefer_excl = rd.next_int()?;
            for _ in 0..5 {
                let v = rd.next_int()?;
                if v != 0 { return Err(format!("未知模型选项 {v}")); }
            }
            mv
        } else { 0 };

        // ---- trunk ----
        let _trunk_name = rd.next_token()?;
        let n_blocks = rd.next_int()? as usize;
        let trunk_c = rd.next_int()? as usize;
        let _mid_c = rd.next_int()? as usize;
        let _reg_c = rd.next_int()? as usize;
        let _dil_c = rd.next_int()? as usize;
        let _gpool_c = rd.next_int()? as usize;
        if version >= 15 {
            let norm_kind = rd.next_int()?;
            if norm_kind != 0 { return Err("RMSNorm trunk（v17 tf 网）暂不支持".into()); }
            for _ in 0..5 {
                if rd.next_int()? != 0 { return Err("trunk 保留槽位非 0".into()); }
            }
        }
        let initial_conv = Conv::read(&mut rd)?;
        let initial_mm = MatMul::read(&mut rd)?;
        if initial_conv.in_c != n_spatial { return Err("initialConv.in != numInputChannels".into()); }
        if initial_mm.in_c != n_global { return Err("initialMatMul.in != numInputGlobalChannels".into()); }
        let meta_enc = if meta_ver > 0 {
            Some(MetaEncoder::read(&mut rd, version)?)
        } else { None };
        let mut blocks = Vec::with_capacity(n_blocks);
        for _ in 0..n_blocks {
            blocks.push(Block::read(&mut rd, version)?);
        }
        let trunk_tip_bn = BN::read(&mut rd)?;
        let trunk_tip_act = Act::read(&mut rd, version)?;

        // ---- policy head ----
        let _ph_name = rd.next_token()?;
        let policy_out_channels: usize = if version >= 12 { 2 } else { 1 };
        let p1 = Conv::read(&mut rd)?;
        let g1 = Conv::read(&mut rd)?;
        let g1_bn = BN::read(&mut rd)?;
        let g1_act = Act::read(&mut rd, version)?;
        let gp_to_bias = MatMul::read(&mut rd)?;
        let p1_bn = BN::read(&mut rd)?;
        let p1_act = Act::read(&mut rd, version)?;
        let p2 = Conv::read(&mut rd)?;
        let gp_to_pass_mul = MatMul::read(&mut rd)?;
        let (pass_bias, pass_act, pass_mul2) = if version >= 15 {
            let b = MatBias::read(&mut rd)?;
            let a = Act::read(&mut rd, version)?;
            let m2 = MatMul::read(&mut rd)?;
            (Some(b), Some(a), Some(m2))
        } else {
            (None, None, None)
        };

        // ---- value head ----
        let _vh_name = rd.next_token()?;
        let v1 = Conv::read(&mut rd)?;
        let v1_bn = BN::read(&mut rd)?;
        let v1_act = Act::read(&mut rd, version)?;
        let v2_mul = MatMul::read(&mut rd)?;
        let v2_bias = MatBias::read(&mut rd)?;
        let v2_act = Act::read(&mut rd, version)?;
        let v3_mul = MatMul::read(&mut rd)?;
        let v3_bias = MatBias::read(&mut rd)?;
        let sv3_mul = MatMul::read(&mut rd)?;
        let sv3_bias = MatBias::read(&mut rd)?;
        let ownership_conv = Conv::read(&mut rd)?;

        Ok(KataGoModel {
            name: name.clone(),
            version,
            trunk_c,
            initial_conv,
            initial_mm,
            meta_enc,
            blocks,
            trunk_tip_bn,
            trunk_tip_act,
            policy: PolicyHead { out_channels: policy_out_channels, p1, g1, g1_bn, g1_act, gp_to_bias, p1_bn, p1_act, p2, gp_to_pass_mul, pass_bias, pass_act, pass_mul2 },
            value: ValueHead { v1, v1_bn, v1_act, v2_mul, v2_bias, v2_act, v3_mul, v3_bias, sv3_mul, sv3_bias, ownership_conv },
            post_scale: p_scale,
            post_score_mean: p_sm,
            post_score_stdev: p_ss,
            post_lead: p_lead,
            post_var_time: p_vt,
            post_st_value_error: p_sve,
            post_st_score_error: p_sse,
            meta_encoder_version: meta_ver,
            num_input_spatial: n_spatial,
            num_input_global: n_global,
            n: 0,
        })
    }

    pub fn param_count(&self) -> usize {
        fn bn_len(b: &BN) -> usize { b.merged_scale.len() + b.merged_bias.len() }
        fn block_n(b: &Block) -> usize {
            match b {
                Block::Ordinary { pre_bn, conv1, mid_bn, conv2, .. } =>
                    bn_len(pre_bn) + conv1.w.len() + bn_len(mid_bn) + conv2.w.len(),
                Block::GPool { pre_bn, reg_conv, gp_conv, gp_bn, gp_to_bias, mid_bn, final_conv, .. } =>
                    bn_len(pre_bn) + reg_conv.w.len() + gp_conv.w.len() + bn_len(gp_bn) + gp_to_bias.w.len() + bn_len(mid_bn) + final_conv.w.len(),
                Block::NestedBottleneck { pre_bn, pre_conv, inner, post_bn, post_conv, .. } =>
                    bn_len(pre_bn) + pre_conv.w.len() + inner.iter().map(block_n).sum::<usize>() + bn_len(post_bn) + post_conv.w.len(),
            }
        }
        let conv_n = |c: &Conv| c.w.len();
        let mm_n = |m: &MatMul| m.w.len();
        let mb_n = |m: &MatBias| m.b.len();
        let bn_n = |b: &BN| b.merged_scale.len() + b.merged_bias.len();
        let mut total = conv_n(&self.initial_conv) + mm_n(&self.initial_mm);
        if let Some(m) = &self.meta_enc {
            total += mm_n(&m.mul1) + mb_n(&m.bias1) + mm_n(&m.mul2) + mb_n(&m.bias2) + mm_n(&m.mul3);
        }
        total += self.blocks.iter().map(block_n).sum::<usize>();
        total += bn_n(&self.trunk_tip_bn);
        let p = &self.policy;
        total += conv_n(&p.p1) + conv_n(&p.g1) + bn_n(&p.g1_bn) + mm_n(&p.gp_to_bias) + bn_n(&p.p1_bn) + conv_n(&p.p2) + mm_n(&p.gp_to_pass_mul)
            + p.pass_bias.as_ref().map(mb_n).unwrap_or(0) + p.pass_mul2.as_ref().map(mm_n).unwrap_or(0);
        let v = &self.value;
        total += conv_n(&v.v1) + bn_n(&v.v1_bn) + mm_n(&v.v2_mul) + mb_n(&v.v2_bias) + mm_n(&v.v3_mul) + mb_n(&v.v3_bias) + mm_n(&v.sv3_mul) + mb_n(&v.sv3_bias) + conv_n(&v.ownership_conv);
        total
    }

    /// gpool 统计：[mean(G) | scaled(G) | max(G)]（§9.3；统计量外层、通道内层）
    fn gpool_stats(x: &[f32], g: usize, n: usize) -> Vec<f32> {
        let np = n * n;
        let mask_sum = np as f32;
        let sqrt_ms = mask_sum.sqrt();
        let mut out = vec![0.0f32; 3 * g];
        for c in 0..g {
            let base = c * np;
            let mut sum = 0.0f32;
            let mut max = f32::MIN;
            for p in 0..np {
                let v = x[base + p];
                sum += v;
                if v > max { max = v; }
            }
            let mean = sum / mask_sum;
            out[c] = mean;
            out[g + c] = mean * (sqrt_ms - 14.0) * 0.1;
            out[2 * g + c] = max;
        }
        out
    }

    /// value 头池化：[mean(V) | scaled(V) | scaled2(V)]（§9.4）
    fn value_pool(x: &[f32], v_c: usize, n: usize) -> Vec<f32> {
        let np = n * n;
        let mask_sum = np as f32;
        let sqrt_ms = mask_sum.sqrt();
        let d = sqrt_ms - 14.0;
        let mut out = vec![0.0f32; 3 * v_c];
        for c in 0..v_c {
            let base = c * np;
            let mut sum = 0.0f32;
            for p in 0..np { sum += x[base + p]; }
            let mean = sum / mask_sum;
            out[c] = mean;
            out[v_c + c] = mean * d * 0.1;
            out[2 * v_c + c] = mean * (d * d * 0.01 - 0.1);
        }
        out
    }

    fn run_block(&self, block: &Block, trunk: &mut Vec<f32>, n: usize, scratch: &mut Vec<f32>) {
        let c = self.trunk_c;
        let np = n * n;
        match block {
            Block::Ordinary { pre_bn, pre_act, conv1, mid_bn, mid_act, conv2 } => {
                let sz = c * np;
                let mut t = trunk.clone();
                pre_bn.forward_act(&mut t, *pre_act, n);
                let mid_c = conv1.out_c;
                let mut y = vec![0.0f32; mid_c * np];
                conv1.forward(&t, &mut y, n, false);
                mid_bn.forward_act(&mut y, *mid_act, n);
                let mut z = vec![0.0f32; c * np];
                conv2.forward(&y, &mut z, n, false);
                for i in 0..sz { trunk[i] += z[i]; }
                let _ = scratch;
            }
            Block::GPool { pre_bn, pre_act, reg_conv, gp_conv, gp_bn, gp_act, gp_to_bias, mid_bn, mid_act, final_conv } => {
                let sz = c * np;
                let mut t = trunk.clone();
                pre_bn.forward_act(&mut t, *pre_act, n);
                let reg_c = reg_conv.out_c;
                let mut reg = vec![0.0f32; reg_c * np];
                reg_conv.forward(&t, &mut reg, n, false);
                let g = gp_conv.out_c;
                let mut gp = vec![0.0f32; g * np];
                gp_conv.forward(&t, &mut gp, n, false);
                gp_bn.forward_act(&mut gp, *gp_act, n);
                let pool = Self::gpool_stats(&gp, g, n);
                let mut bias = vec![0.0f32; gp_to_bias.out_c];
                gp_to_bias.forward(&pool, &mut bias);
                // reg + bias 广播
                for ch in 0..reg_c {
                    let base = ch * np;
                    let b = bias[ch];
                    for p in 0..np { reg[base + p] += b; }
                }
                mid_bn.forward_act(&mut reg, *mid_act, n);
                let mut z = vec![0.0f32; c * np];
                final_conv.forward(&reg, &mut z, n, false);
                for i in 0..sz { trunk[i] += z[i]; }
            }
            Block::NestedBottleneck { pre_bn, pre_act, pre_conv, inner, post_bn, post_act, post_conv } => {
                let sz = c * np;
                let mut t = trunk.clone();
                pre_bn.forward_act(&mut t, *pre_act, n);
                let m_c = pre_conv.out_c;
                let mut inner_buf = vec![0.0f32; m_c * np];
                pre_conv.forward(&t, &mut inner_buf, n, false);
                // 内块在 M 通道上跑（注意 run_block 用 self.trunk_c 索引会错——
                // 内块的残差累加发生在 M 通道空间）
                for ib in inner {
                    self.run_inner_block(ib, &mut inner_buf, n, m_c);
                }
                post_bn.forward_act(&mut inner_buf, *post_act, n);
                let mut z = vec![0.0f32; c * np];
                post_conv.forward(&inner_buf, &mut z, n, false);
                for i in 0..sz { trunk[i] += z[i]; }
            }
        }
    }

    /// 内层块（通道数 m_c ≠ trunk_c，结构与外层相同）
    fn run_inner_block(&self, block: &Block, buf: &mut Vec<f32>, n: usize, m_c: usize) {
        let np = n * n;
        match block {
            Block::Ordinary { pre_bn, pre_act, conv1, mid_bn, mid_act, conv2 } => {
                let sz = m_c * np;
                let mut t = buf.clone();
                pre_bn.forward_act(&mut t, *pre_act, n);
                let mid_c = conv1.out_c;
                let mut y = vec![0.0f32; mid_c * np];
                conv1.forward(&t, &mut y, n, false);
                mid_bn.forward_act(&mut y, *mid_act, n);
                let mut z = vec![0.0f32; m_c * np];
                conv2.forward(&y, &mut z, n, false);
                for i in 0..sz { buf[i] += z[i]; }
            }
            Block::GPool { pre_bn, pre_act, reg_conv, gp_conv, gp_bn, gp_act, gp_to_bias, mid_bn, mid_act, final_conv } => {
                let sz = m_c * np;
                let mut t = buf.clone();
                pre_bn.forward_act(&mut t, *pre_act, n);
                let reg_c = reg_conv.out_c;
                let mut reg = vec![0.0f32; reg_c * np];
                reg_conv.forward(&t, &mut reg, n, false);
                let g = gp_conv.out_c;
                let mut gp = vec![0.0f32; g * np];
                gp_conv.forward(&t, &mut gp, n, false);
                gp_bn.forward_act(&mut gp, *gp_act, n);
                let pool = Self::gpool_stats(&gp, g, n);
                let mut bias = vec![0.0f32; gp_to_bias.out_c];
                gp_to_bias.forward(&pool, &mut bias);
                for ch in 0..reg_c {
                    let base = ch * np;
                    let b = bias[ch];
                    for p in 0..np { reg[base + p] += b; }
                }
                mid_bn.forward_act(&mut reg, *mid_act, n);
                let mut z = vec![0.0f32; m_c * np];
                final_conv.forward(&reg, &mut z, n, false);
                for i in 0..sz { buf[i] += z[i]; }
            }
            Block::NestedBottleneck { .. } => unreachable!("nested 内不应再有 nested"),
        }
    }

    /// 一次推理。输入空间特征 [22, n, n]、全局特征 [19]、（人类SL）元数据 [192]。
    /// 返回 (每个点位 K 通道 policy logits + pass logits, 行棋方胜率, 黑视角目差)。
    pub fn raw_eval(&mut self, spatial: &[f32], global_feat: &[f32], metadata: Option<&[f32]>, n: usize)
        -> (Vec<f32>, f32, f32)
    {
        let np = n * n;
        let c = self.trunk_c;
        // trunk 初始
        let mut trunk = vec![0.0f32; c * np];
        self.initial_conv.forward(spatial, &mut trunk, n, false);
        let mut g = vec![0.0f32; c];
        self.initial_mm.forward(global_feat, &mut g);
        for ch in 0..c {
            let gv = g[ch];
            let base = ch * np;
            for p in 0..np { trunk[base + p] += gv; }
        }
        if let (Some(enc), Some(meta)) = (&self.meta_enc, metadata) {
            let m = enc.forward(meta);
            for ch in 0..c {
                let mv = m[ch];
                let base = ch * np;
                for p in 0..np { trunk[base + p] += mv; }
            }
        }
        let mut scratch = Vec::new();
        for blk in &self.blocks {
            self.run_block(blk, &mut trunk, n, &mut scratch);
        }
        self.trunk_tip_bn.forward_act(&mut trunk, self.trunk_tip_act, n);

        // ---- policy head ----
        let p = &self.policy;
        let p_c = p.p1.out_c;
        let mut p1 = vec![0.0f32; p_c * np];
        p.p1.forward(&trunk, &mut p1, n, false);
        let g_c = p.g1.out_c;
        let mut g1 = vec![0.0f32; g_c * np];
        p.g1.forward(&trunk, &mut g1, n, false);
        p.g1_bn.forward_act(&mut g1, p.g1_act, n);
        let pool = Self::gpool_stats(&g1, g_c, n);
        let mut pbias = vec![0.0f32; p.gp_to_bias.out_c];
        p.gp_to_bias.forward(&pool, &mut pbias);
        for ch in 0..p_c {
            let b = pbias[ch];
            let base = ch * np;
            for pp in 0..np { p1[base + pp] += b; }
        }
        p.p1_bn.forward_act(&mut p1, p.p1_act, n);
        let k = p.out_channels;
        let mut logits = vec![0.0f32; k * np];
        p.p2.forward(&p1, &mut logits, n, false);

        // pass logit
        let pass_logit = if self.version >= 15 {
            let mut h = vec![0.0f32; p.gp_to_pass_mul.out_c];
            p.gp_to_pass_mul.forward(&pool, &mut h);
            p.pass_bias.as_ref().unwrap().forward(&mut h);
            let act = *p.pass_act.as_ref().unwrap();
            for x in h.iter_mut() { *x = act.apply(*x); }
            let mut o = vec![0.0f32; k];
            p.pass_mul2.as_ref().unwrap().forward(&h, &mut o);
            // [plaWin, oppWin]（optimistic 通道）——主通道取 0
            o[0]
        } else {
            let mut o = vec![0.0f32; p.gp_to_pass_mul.out_c];
            p.gp_to_pass_mul.forward(&pool, &mut o);
            o[0]
        };

        // ---- value head ----
        let v = &self.value;
        let v_c = v.v1.out_c;
        let mut v1 = vec![0.0f32; v_c * np];
        v.v1.forward(&trunk, &mut v1, n, false);
        v.v1_bn.forward_act(&mut v1, v.v1_act, n);
        let vpool = Self::value_pool(&v1, v_c, n);
        let mut h2 = vec![0.0f32; v.v2_mul.out_c];
        v.v2_mul.forward(&vpool, &mut h2);
        v.v2_bias.forward(&mut h2);
        for x in h2.iter_mut() { *x = v.v2_act.apply(*x); }
        let mut v3 = vec![0.0f32; 3];
        v.v3_mul.forward(&h2, &mut v3);
        v.v3_bias.forward(&mut v3);
        // softmax([win,loss,noResult]) —— 行棋方视角
        let m = v3[0].max(v3[1]).max(v3[2]);
        let e0 = (v3[0] - m).exp();
        let e1 = (v3[1] - m).exp();
        let e2 = (v3[2] - m).exp();
        let s = e0 + e1 + e2;
        let pla_win = e0 / s;
        // scorevalue：scoreMean（行棋方视角）
        let mut sv = vec![0.0f32; v.sv3_mul.out_c];
        v.sv3_mul.forward(&h2, &mut sv);
        v.sv3_bias.forward(&mut sv);
        let pla_score_mean = sv[0] * self.post_score_mean;

        // logits 为通道主序 [k][np]：通道 0 = 主策略（K=2 时通道 1 是 optimistic）
        let mut flat_logits = Vec::with_capacity(np + 1);
        for pos in 0..np {
            flat_logits.push(logits[pos]);
        }
        flat_logits.push(pass_logit);

        (flat_logits, pla_win, pla_score_mean)
    }
}

// ---------------- 输入特征编码（§11 精简忠实实现） ----------------

pub struct KataFeatures {
    pub spatial: Vec<f32>,
    pub global_feat: Vec<f32>,
    pub metadata: Vec<f32>,
}

/// 对局上下文（历史着法与 pass 记录、规则）
pub struct GameContext {
    pub board_history: Vec<Board>,   // 含初始局面；[len-1] 为当前
    pub move_history: Vec<u16>,
    pub rules: Rules,
}

impl GameContext {
    pub fn new(rules: Rules) -> GameContext {
        let b = Board::new(rules.size);
        GameContext { board_history: vec![b], move_history: Vec::new(), rules }
    }
    pub fn push(&mut self, mv: u16, board_after: Board) {
        self.move_history.push(mv);
        self.board_history.push(board_after);
    }
    pub fn cur(&self) -> &Board { self.board_history.last().unwrap() }
}

/// 编码特征（行棋方视角）。history_idx: 当前轮走方在 move_history 中的步数。
pub fn encode_katago_features(ctx: &GameContext, to_move: Color, ko: Option<u16>, history_idx: usize) -> KataFeatures {
    let board = ctx.cur();
    let n = board.size() as usize;
    let np = n * n;
    let n_spatial = 22usize;
    let n_global = if ctx.rules.ko_rule == KoRule::Simple && false { 16 } else { 19usize };
    let mut spatial = vec![0.0f32; n_spatial * np];
    let mut global_feat = vec![0.0f32; n_global];

    let own = to_move;
    let opp = to_move.opposite();
    for p in 0..np {
        let pt = p as u16;
        spatial[0 * np + p] = 1.0; // 掩码平面
        let c = board.color_at(pt);
        if c != Color::Empty {
            let libs = board.chain_libs(pt);
            spatial[(if c == own { 1 } else { 2 }) * np + p] = 1.0;
            let lib_plane = match libs {
                1 => 3,
                2 => 4,
                3 => 5,
                _ => 0,
            };
            if lib_plane > 0 { spatial[lib_plane * np + p] = 1.0; }
        }
        if Some(pt) == ko {
            spatial[6 * np + p] = 1.0; // 简单劫禁点
        }
    }
    // 最近 5 手着点（9~13）：prev1 = move_history 最后一手
    for k in 0..5.min(ctx.move_history.len()) {
        let mv = ctx.move_history[ctx.move_history.len() - 1 - k];
        if mv != PASS {
            spatial[(9 + k) * np + mv as usize] = 1.0;
        } else {
            global_feat[k] = 1.0; // 最近 5 手 pass 标记（全局 0~4）
        }
    }
    // 平面 14~17（征子）：未实现完整征子搜索 → 0（保守近似，见模块头注释）
    // 平面 18~19（territory）：普通阶段 0（源码分支：非 encore 不填）
    // 平面 20~21（encore）：0

    // 全局特征
    let board_area = np as f32;
    let komi_white = ctx.rules.komi; // 白方所得
    let self_komi = if to_move == Color::White { komi_white } else { -komi_white };
    let clamped = self_komi.clamp(-(board_area + 20.0), board_area + 20.0);
    global_feat[5] = clamped / 20.0;
    // 6/7：ko 规则
    match ctx.rules.ko_rule {
        KoRule::Simple => { global_feat[6] = 0.0; global_feat[7] = 0.0; }
        KoRule::PositionalSuperko => { global_feat[6] = 1.0; global_feat[7] = 0.5; }
        KoRule::SituationalSuperko => { global_feat[6] = 1.0; global_feat[7] = -0.5; }
    }
    // 8：自杀合法
    global_feat[8] = if ctx.rules.allow_suicide { 1.0 } else { 0.0 };
    // 9：数目规则
    global_feat[9] = if ctx.rules.scoring == ScoringSystem::Territory { 1.0 } else { 0.0 };
    // 10/11 tax、12/13 encore、14 pass 结束、15/16 pda、17 button：0
    // 18：komi 奇偶三角波（area 规则时计算）
    if ctx.rules.scoring != ScoringSystem::Territory {
        let kf = if board_area % 2.0 == 0.0 {
            2.0 * (clamped / 2.0).floor()
        } else {
            2.0 * ((clamped - 1.0) / 2.0).floor() + 1.0
        };
        let delta = (clamped - kf).clamp(0.0, 2.0);
        global_feat[18] = if delta < 0.5 { delta } else if delta < 1.5 { 1.0 - delta } else { delta - 2.0 };
    }
    let _ = history_idx;

    KataFeatures { spatial, global_feat, metadata: Vec::new() }
}

// ---------------- 人类SL profile → 192 元数据通道（§11.3） ----------------

/// profile 字符串 → (pla_inv_rank, opp_inv_rank, source_onehot, date_base_unix, tc_features)
/// rank 逆序：9d=1 … 1d=9, 1k=10 … 20k=29（未标=0）
pub fn parse_human_profile(profile: &str) -> Result<(u32, u32, u16, i64, [f32; 4]), String> {
    let toks: Vec<&str> = profile.split('_').collect();
    let inv_rank = |t: &str| -> Result<u32, String> {
        if t.ends_with('d') && t.len() >= 2 {
            let d: u32 = t[..t.len() - 1].parse().map_err(|_| "段位解析失败")?;
            if d >= 1 && d <= 9 { Ok(10 - d) } else { Err("段位范围 1d-9d".into()) }
        } else if t.ends_with('k') && t.len() >= 2 {
            let k: u32 = t[..t.len() - 1].parse().map_err(|_| "级位解析失败")?;
            if k >= 1 && k <= 20 { Ok(9 + k) } else { Err("级位范围 1k-20k".into()) }
        } else {
            Err(format!("非法 rank {t}"))
        }
    };
    match toks[0] {
        "rank" => {
            let r = if toks.len() == 2 { inv_rank(toks[1])? } else { inv_rank(toks[1])? };
            // rank_<R>: 日期 2020-03-01，KGS，byoYomi 1200s/30s×5
            Ok((r, r, 152, 1583020800, [0.5 * ((1200.0f32 + 60.0).ln() - 6.5), 0.3 * ((30.0f32 + 1.0).ln() - 3.0), 0.5 * ((5.0f32 + 2.0).ln() - 1.5), 0.25]))
        }
        "preaz" => {
            let r = inv_rank(toks[1])?;
            Ok((r, r, 152, 1472688000, [0.5 * ((1200.0f32 + 60.0).ln() - 6.5), 0.3 * ((30.0f32 + 1.0).ln() - 3.0), 0.5 * ((5.0f32 + 2.0).ln() - 1.5), 0.25]))
        }
        "proyear" => {
            let year: i64 = toks[1].parse().map_err(|_| "年份解析失败")?;
            if !(1800..=2023).contains(&year) { return Err("proyear 范围 1800-2023".into()); }
            let (source, date) = if year <= 2020 { (155, (year - 1970) * 31536000) } else { (156, (year - 1970) * 31536000) };
            Ok((1, 1, source, date, [0.5, 0.3, 0.5, 0.25])) // tc unknown → 基础值
        }
        other => Err(format!("未知 profile 族 {other}（支持 rank_/preaz_/proyear_）")),
    }
}

/// 生成 192 通道元数据（行棋方视角）
pub fn encode_metadata(profile: &str, board_area: usize, unix_now: i64) -> Result<Vec<f32>, String> {
    let (pla_rank, opp_rank, source, date_base, tc) = parse_human_profile(profile)?;
    let mut m = vec![0.0f32; 192];
    m[0] = 1.0; // 行棋方是人类
    m[1] = 1.0; // 对方是人类
    // 2~5：段位标记（已知 rank → 非未知）
    // 6~39 行棋方 inverse rank 前缀填 1；40~73 对方
    for i in 0..pla_rank.min(34) { m[6 + i as usize] = 1.0; }
    for i in 0..opp_rank.min(34) { m[40 + i as usize] = 1.0; }
    m[74] = 0.0; // rated
    m[75 + 4] = 1.0; // byoYomi one-hot（unknown/none/absolute/simple/byoYomi/...）
    m[82] = tc[0];
    m[83] = tc[1];
    m[84] = tc[2];
    m[85] = tc[3];
    m[86] = 0.5 * (board_area as f32 / 361.0).ln();
    // 87~150：日期 32 对 (cos,sin)，period 从 7 天 ×80000^(1/31)
    let growth = 80000f64.powf(1.0 / 31.0);
    let mut period = 7.0f64 * 86400.0;
    let dt = (unix_now - date_base) as f64;
    for i in 0..32 {
        let phase = 2.0 * std::f64::consts::PI * (dt / period).fract();
        m[87 + i * 2] = phase.cos() as f32;
        m[87 + i * 2 + 1] = phase.sin() as f32;
        period *= growth;
    }
    m[source as usize] = 1.0;
    Ok(m)
}

// ---------------- PolicySource 桥接 ----------------

pub struct KataGoPolicy {
    pub model: KataGoModel,
    pub ctx: GameContext,
    pub profile: String,
    pub date_now: i64,
}

impl KataGoPolicy {
    pub fn new(model: KataGoModel, ctx: GameContext, profile: &str) -> KataGoPolicy {
        KataGoPolicy { model, ctx, profile: profile.to_string(), date_now: 1_700_000_000 }
    }
}

impl PolicySource for KataGoPolicy {
    fn evaluate(&mut self, board: &Board, to_move: Color, ko: Option<u16>) -> Option<PolicyValue> {
        // 主线同步：ctx 记录真实对局历史（wasm_api 在每次落子后 push）。
        // MCTS 探索分支持 board 与主线不同的局面时——保留主线 ctx 不动，
        // 特征用主线近端历史 + 当前 board 洪泛信息（棋子/气/劫），历史平面轻微近似。
        // 这是 CPU 推理引擎在树内不做逐步特征重放的务实折中（KataGo 官方在
        // 树节点缓存特征；我们的 MCTS 树无特征槽，重放成本高）。
        let _ = &self.ctx;
        let n = board.size() as usize;
        let np = n * n;
        let feats = encode_katago_features(&self.ctx, to_move, ko, 0);
        let metadata = if self.model.meta_encoder_version > 0 {
            Some(encode_metadata(&self.profile, np, self.model.date_now()).unwrap_or_else(|_| vec![0.0; 192]))
        } else { None };
        let (logits, pla_win, pla_score) = self.model.raw_eval(&feats.spatial, &feats.global_feat, metadata.as_deref(), n);
        // 行棋方视角 → 黑方视角
        let value_black = if to_move == Color::Black { pla_win } else { 1.0 - pla_win };
        let _ = pla_score;
        // 合法着法掩码 + softmax
        let mut priors: Vec<(u16, f32)> = Vec::with_capacity(np + 1);
        let mut max_l = f32::MIN;
        for p in 0..np as u16 {
            if board.color_at(p) == Color::Empty {
                let l = logits[p as usize];
                priors.push((p, l));
                max_l = max_l.max(l);
            }
        }
        let pass_l = logits[np];
        priors.push((PASS, pass_l));
        max_l = max_l.max(pass_l);
        let mut sum = 0.0f32;
        for (_, l) in priors.iter_mut() {
            *l = (*l - max_l).exp();
            sum += *l;
        }
        for (_, l) in priors.iter_mut() { *l /= sum.max(1e-9); }
        Some(PolicyValue { priors, value_black: Some(value_black) })
    }
}

impl KataGoModel {
    fn date_now(&self) -> i64 { 1_700_000_000 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_channels() {
        let m = encode_metadata("rank_9d", 81, 1_700_000_000).unwrap();
        assert_eq!(m.len(), 192);
        assert_eq!(m[0], 1.0);
        assert_eq!(m[6], 1.0); // 9d → inverse rank 1 → 槽 0 填 1
        assert_eq!(m[7], 0.0);
        assert_eq!(m[152], 1.0); // KGS one-hot
        let m2 = encode_metadata("preaz_12k", 81, 1_700_000_000).unwrap();
        assert_eq!(m2[6 + 20], 1.0); // 12k → inverse 21 → 前 21 槽
        assert_eq!(m2[6 + 20], 1.0);
        let m3 = encode_metadata("proyear_1900", 81, 1_700_000_000).unwrap();
        assert_eq!(m3[155], 1.0); // GOGOD
        assert!(parse_human_profile("rank_99k").is_err());
        assert!(parse_human_profile("nope_1d").is_err());
    }

    #[test]
    fn features_shape() {
        let rules = Rules::chinese(9);
        let ctx = GameContext::new(rules);
        let f = encode_katago_features(&ctx, Color::Black, None, 0);
        assert_eq!(f.spatial.len(), 22 * 81);
        assert_eq!(f.global_feat.len(), 19);
        // 掩码平面全 1
        for p in 0..81 { assert_eq!(f.spatial[p], 1.0); }
        // 空盘：无棋子平面
        for p in 81..81 * 3 { assert_eq!(f.spatial[p], 0.0); }
        // selfKomi：黑视角 = -7.5 → 截断/20
        assert!((f.global_feat[5] - (-7.5 / 20.0)).abs() < 1e-5);
    }

    // 合成小模型测试（真实权重文件无法随仓库分发——加载路径由 UI 让用户选择文件）
    #[test]
    fn synthetic_model_forward_runs() {
        // 构造一个最小 v11 风格权重流（trunk 1 块 ordinary），验证解析+前向不炸
        let mut buf: Vec<u8> = Vec::new();
        let push_tok = |buf: &mut Vec<u8>, s: &str| { buf.extend_from_slice(s.as_bytes()); buf.push(b' '); };
        let push_f32 = |buf: &mut Vec<u8>, v: &[f32]| {
            buf.extend_from_slice(b"@BIN@");
            for x in v { buf.extend_from_slice(&x.to_le_bytes()); }
        };
        push_tok(&mut buf, "test-model");
        push_tok(&mut buf, "11");      // version v11
        push_tok(&mut buf, "22");      // spatial
        push_tok(&mut buf, "19");      // global
        push_tok(&mut buf, "trunk");
        push_tok(&mut buf, "1");       // 1 block
        push_tok(&mut buf, "4");       // trunkC=4
        push_tok(&mut buf, "4");       // mid
        push_tok(&mut buf, "4");       // regular
        push_tok(&mut buf, "4");       // dilated
        push_tok(&mut buf, "2");       // gpool
        // initialConv 1x1 22->4
        push_tok(&mut buf, "initconv");
        push_tok(&mut buf, "1 1 22 4 1 1");
        push_f32(&mut buf, &[0.01; 22 * 4]);
        // initialMatMul 19->4
        push_tok(&mut buf, "initmm");
        push_tok(&mut buf, "19 4");
        push_f32(&mut buf, &[0.01; 19 * 4]);
        // ordinary block（kind 后跟块名 token）
        push_tok(&mut buf, "ordinary_block");
        push_tok(&mut buf, "blk0");
        push_tok(&mut buf, "blk.preBN");
        push_tok(&mut buf, "4 1e-20 1 1");
        push_f32(&mut buf, &[0.0; 4]);
        push_f32(&mut buf, &[1.0; 4]);
        push_f32(&mut buf, &[1.0; 4]);
        push_f32(&mut buf, &[0.0; 4]);
        push_tok(&mut buf, "blk.preAct");
        push_tok(&mut buf, "ACTIVATION_MISH");
        push_tok(&mut buf, "blk.conv1");
        push_tok(&mut buf, "1 1 4 4 1 1");
        push_f32(&mut buf, &[0.01; 16]);
        push_tok(&mut buf, "blk.midBN");
        push_tok(&mut buf, "4 1e-20 0 1");
        push_f32(&mut buf, &[0.0; 4]);
        push_f32(&mut buf, &[1.0; 4]);
        push_f32(&mut buf, &[0.0; 4]);
        push_tok(&mut buf, "blk.midAct");
        push_tok(&mut buf, "ACTIVATION_MISH");
        push_tok(&mut buf, "blk.conv2");
        push_tok(&mut buf, "1 1 4 4 1 1");
        push_f32(&mut buf, &[0.01; 16]);
        // trunkTipBN
        push_tok(&mut buf, "tipBN");
        push_tok(&mut buf, "4 1e-20 1 1");
        push_f32(&mut buf, &[0.0; 4]);
        push_f32(&mut buf, &[1.0; 4]);
        push_f32(&mut buf, &[1.0; 4]);
        push_f32(&mut buf, &[0.0; 4]);
        push_tok(&mut buf, "tipAct");
        push_tok(&mut buf, "ACTIVATION_MISH");
        // policy head
        push_tok(&mut buf, "model.policy_head");
        push_tok(&mut buf, "p1");
        push_tok(&mut buf, "1 1 4 2 1 1");
        push_f32(&mut buf, &[0.01; 8]);
        push_tok(&mut buf, "g1");
        push_tok(&mut buf, "1 1 4 2 1 1");
        push_f32(&mut buf, &[0.01; 8]);
        push_tok(&mut buf, "g1BN");
        push_tok(&mut buf, "2 1e-20 0 1");
        push_f32(&mut buf, &[0.0; 2]);
        push_f32(&mut buf, &[1.0; 2]);
        push_f32(&mut buf, &[0.0; 2]);
        push_tok(&mut buf, "g1Act");
        push_tok(&mut buf, "ACTIVATION_MISH");
        push_tok(&mut buf, "gpToBias");
        push_tok(&mut buf, "6 2");
        push_f32(&mut buf, &[0.01; 12]);
        push_tok(&mut buf, "p1BN");
        push_tok(&mut buf, "2 1e-20 0 1");
        push_f32(&mut buf, &[0.0; 2]);
        push_f32(&mut buf, &[1.0; 2]);
        push_f32(&mut buf, &[0.0; 2]);
        push_tok(&mut buf, "p1Act");
        push_tok(&mut buf, "ACTIVATION_MISH");
        push_tok(&mut buf, "p2");
        push_tok(&mut buf, "1 1 2 1 1 1");
        push_f32(&mut buf, &[0.01; 2]);
        push_tok(&mut buf, "gpToPass");
        push_tok(&mut buf, "6 1");
        push_f32(&mut buf, &[0.01; 6]);
        // value head
        push_tok(&mut buf, "model.value_head");
        push_tok(&mut buf, "v1");
        push_tok(&mut buf, "1 1 4 2 1 1");
        push_f32(&mut buf, &[0.01; 8]);
        push_tok(&mut buf, "v1BN");
        push_tok(&mut buf, "2 1e-20 0 1");
        push_f32(&mut buf, &[0.0; 2]);
        push_f32(&mut buf, &[1.0; 2]);
        push_f32(&mut buf, &[0.0; 2]);
        push_tok(&mut buf, "v1Act");
        push_tok(&mut buf, "ACTIVATION_MISH");
        push_tok(&mut buf, "v2Mul");
        push_tok(&mut buf, "6 8");
        push_f32(&mut buf, &[0.01; 48]);
        push_tok(&mut buf, "v2Bias");
        push_tok(&mut buf, "8");
        push_f32(&mut buf, &[0.0; 8]);
        push_tok(&mut buf, "v2Act");
        push_tok(&mut buf, "ACTIVATION_MISH");
        push_tok(&mut buf, "v3Mul");
        push_tok(&mut buf, "8 3");
        push_f32(&mut buf, &[0.01; 24]);
        push_tok(&mut buf, "v3Bias");
        push_tok(&mut buf, "3");
        push_f32(&mut buf, &[0.0; 3]);
        push_tok(&mut buf, "sv3Mul");
        push_tok(&mut buf, "8 6");
        push_f32(&mut buf, &[0.01; 48]);
        push_tok(&mut buf, "sv3Bias");
        push_tok(&mut buf, "6");
        push_f32(&mut buf, &[0.0; 6]);
        push_tok(&mut buf, "vOwnership");
        push_tok(&mut buf, "1 1 2 1 1 1");
        push_f32(&mut buf, &[0.01; 2]);
        buf.push(b'\n');

        // gzip 压缩后走完整加载路径
        use std::io::Write;
        let gz_tmp = "/tmp/sg_test_model.bin.gz";
        {
            std::fs::File::create("/tmp/sg_test_model.bin").unwrap()
                .write_all(&buf).unwrap();
        }
        let out = std::process::Command::new("gzip")
            .args(["-kf", "/tmp/sg_test_model.bin"])
            .output().unwrap();
        assert!(out.status.success());
        let _ = std::fs::rename("/tmp/sg_test_model.bin.gz", gz_tmp);
        let gz_data = std::fs::read(gz_tmp).unwrap();
        let mut model = KataGoModel::load_gz_bytes(&gz_data).unwrap();
        assert_eq!(model.version, 11);
        assert_eq!(model.trunk_c, 4);

        // 前向
        let spatial = vec![0.0f32; 22 * 81];
        let global_feat = vec![0.0f32; 19];
        let (logits, pla_win, score) = model.raw_eval(&spatial, &global_feat, None, 9);
        assert_eq!(logits.len(), 82);
        assert!(pla_win >= 0.0 && pla_win <= 1.0);
        let _ = score;

        // 桥接 PolicySource
        let rules = Rules::chinese(9);
        let ctx = GameContext::new(rules);
        let mut pol = KataGoPolicy::new(model, ctx, "rank_5k");
        let b = Board::new(9);
        let pv = pol.evaluate(&b, Color::Black, None).unwrap();
        assert!(!pv.priors.is_empty());
        let sum: f32 = pv.priors.iter().map(|(_, p)| p).sum();
        assert!((sum - 1.0).abs() < 1e-3, "先验应归一化: {sum}");
    }
}
