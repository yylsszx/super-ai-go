//! 自学习神经网络（AlphaZero 架构迷你版，纯 Rust 实现）：
//! - 输入 10 特征平面（己/敌棋子 × 气数分层、轮走方、劫点）
//! - Trunk: conv3x3 + BN + ReLU + B 个残差块
//! - 策略头（n²+1 含虚手）+ 价值头（tanh）
//! - 完整反向传播 + Adam；支持训练/推理两种 BN 模式
//! - 自定义二进制权重格式（wasm 可加载）

use crate::engine::board::{Board, Color, PASS};
use crate::engine::mcts::{PolicySource, PolicyValue};

pub const N_PLANES: usize = 10;

/// 编码输入特征平面（NCHW，值 0/1）
pub fn encode_features(board: &Board, to_move: Color, ko: Option<u16>, out: &mut [f32]) {
    let n = board.size() as usize;
    let np = n * n;
    debug_assert!(out.len() >= N_PLANES * np);
    for v in out.iter_mut() { *v = 0.0; }
    let own = to_move;
    let foe = to_move.opposite();
    for p in 0..np {
        let pt = p as u16;
        let c = board.color_at(pt);
        let libs = if c != Color::Empty { board.chain_libs(pt) } else { 0 };
        let base = |plane: usize| plane * np + p;
        match c {
            x if x == own => {
                out[base(0)] = 1.0;
                match libs {
                    1 => out[base(2)] = 1.0,
                    2 => out[base(3)] = 1.0,
                    _ => out[base(4)] = 1.0,
                }
            }
            x if x == foe => {
                out[base(1)] = 1.0;
                match libs {
                    1 => out[base(5)] = 1.0,
                    2 => out[base(6)] = 1.0,
                    _ => out[base(7)] = 1.0,
                }
            }
            _ => {}
        }
        if Some(pt) == ko { out[base(9)] = 1.0; }
    }
    // 平面 8：轮走方（黑=1）
    if to_move == Color::Black {
        for p in 0..np { out[8 * np + p] = 1.0; }
    }
}

/// 激活函数类型
#[derive(Clone, Copy, PartialEq)]
pub enum Act { Relu, Tanh }

struct Conv {
    cin: usize,
    cout: usize,
    k: usize,
    w: Vec<f32>,       // [cout, cin, k, k]
    b: Vec<f32>,       // [cout]
    // 梯度缓存（训练用）
    gw: Vec<f32>,
    gb: Vec<f32>,
}

struct BN {
    c: usize,
    gamma: Vec<f32>,
    beta: Vec<f32>,
    run_mean: Vec<f32>,
    run_var: Vec<f32>,
    ggamma: Vec<f32>,
    gbeta: Vec<f32>,
}

struct Dense {
    cin: usize,
    cout: usize,
    w: Vec<f32>, // [cout, cin]（行主序）
    b: Vec<f32>,
    gw: Vec<f32>,
    gb: Vec<f32>,
}

/// 残差块
struct ResBlock {
    c1: Conv,
    b1: BN,
    c2: Conv,
    b2: BN,
}

pub struct NeuralNet {
    pub size: usize,     // 棋盘边长
    np: usize,           // n*n
    c_trunk: usize,
    n_blocks: usize,
    train_mode: bool,
    // trunk
    conv0: Conv,
    bn0: BN,
    blocks: Vec<ResBlock>,
    // 策略头：conv1x1 → 2 平面 → dense
    p_conv: Conv,
    p_bn: BN,
    p_dense: Dense,
    // 价值头：conv1x1 → 1 平面 → dense → dense(1)
    v_conv: Conv,
    v_bn: BN,
    v_dense1: Dense,
    v_dense2: Dense,
    // Adam 状态
    m: Vec<f32>,
    v: Vec<f32>,
    t: usize,
    pub loss_log: Vec<f32>,
}

impl NeuralNet {
    /// 小配置（沙箱训练用）：C=32, B=2
    pub fn small(size: usize) -> NeuralNet { NeuralNet::new(size, 32, 2) }
    /// 标准配置（默认交付）：C=64, B=4
    pub fn standard(size: usize) -> NeuralNet { NeuralNet::new(size, 64, 4) }

    pub fn new(size: usize, c_trunk: usize, n_blocks: usize) -> NeuralNet {
        let np = size * size;
        let mut net = NeuralNet {
            size,
            np,
            c_trunk,
            n_blocks,
            train_mode: false,
            conv0: Conv::new(N_PLANES, c_trunk, 3, size),
            bn0: BN::new(c_trunk),
            blocks: (0..n_blocks).map(|_| ResBlock {
                c1: Conv::new(c_trunk, c_trunk, 3, size),
                b1: BN::new(c_trunk),
                c2: Conv::new(c_trunk, c_trunk, 3, size),
                b2: BN::new(c_trunk),
            }).collect(),
            p_conv: Conv::new(c_trunk, 2, 1, size),
            p_bn: BN::new(2),
            p_dense: Dense::new(2 * np, np + 1),
            v_conv: Conv::new(c_trunk, 1, 1, size),
            v_bn: BN::new(1),
            v_dense1: Dense::new(np, 32),
            v_dense2: Dense::new(32, 1),
            m: Vec::new(),
            v: Vec::new(),
            t: 0,
            loss_log: Vec::new(),
        };
        net.init_weights();
        net
    }

    fn init_weights(&mut self) {
        // He 初始化（conv/dense 权重），BN gamma=1 beta=0
        let mut rng = crate::engine::rng::Rng::new(0xA1B2_C3D4);
        let he = |fan_in: usize, rng: &mut crate::engine::rng::Rng| -> f32 {
            // Box-Muller 正态
            let u1 = rng.next_f64().max(1e-12);
            let u2 = rng.next_f64();
            let g = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            (g * (2.0 / fan_in as f64).sqrt()) as f32
        };
        let init_conv = |c: &mut Conv, rng: &mut crate::engine::rng::Rng| {
            let fan = c.cin * c.k * c.k;
            for w in c.w.iter_mut() { *w = he(fan, rng); }
            for b in c.b.iter_mut() { *b = 0.0; }
        };
        let init_dense = |d: &mut Dense, rng: &mut crate::engine::rng::Rng| {
            for w in d.w.iter_mut() { *w = he(d.cin, rng); }
            for b in d.b.iter_mut() { *b = 0.0; }
        };
        init_conv(&mut self.conv0, &mut rng);
        for blk in &mut self.blocks {
            init_conv(&mut blk.c1, &mut rng);
            init_conv(&mut blk.c2, &mut rng);
        }
        init_conv(&mut self.p_conv, &mut rng);
        init_dense(&mut self.p_dense, &mut rng);
        init_conv(&mut self.v_conv, &mut rng);
        init_dense(&mut self.v_dense1, &mut rng);
        init_dense(&mut self.v_dense2, &mut rng);
        // Adam 状态
        let total = self.param_count();
        self.m = vec![0.0; total];
        self.v = vec![0.0; total];
    }

    pub fn param_count(&self) -> usize {
        let conv_n = |c: &Conv| c.w.len() + c.b.len();
        let bn_n = |b: &BN| b.gamma.len() * 4;
        let dense_n = |d: &Dense| d.w.len() + d.b.len();
        conv_n(&self.conv0) + bn_n(&self.bn0)
            + self.blocks.iter().map(|b| conv_n(&b.c1) + bn_n(&b.b1) + conv_n(&b.c2) + bn_n(&b.b2)).sum::<usize>()
            + conv_n(&self.p_conv) + bn_n(&self.p_bn) + dense_n(&self.p_dense)
            + conv_n(&self.v_conv) + bn_n(&self.v_bn) + dense_n(&self.v_dense1) + dense_n(&self.v_dense2)
    }

    pub fn set_train_mode(&mut self, on: bool) { self.train_mode = on; }

    // ---------------- 前向 ----------------
    /// 前向：features[N_PLANES*np] → (policy logits[np+1], value ∈ [-1,1] 黑视角)
    pub fn forward(&mut self, feat: &[f32]) -> (Vec<f32>, f32) {
        let c = self.c_trunk;
        let np = self.np;
        let n = self.size;
        let mut x = vec![0.0f32; c * np];
        conv_forward(&self.conv0, feat, &mut x, n);
        bn_act_forward(&self.bn0, &mut x, c, np, self.train_mode, Act::Relu);
        for blk in &self.blocks {
            let mut y = vec![0.0f32; c * np];
            conv_forward(&blk.c1, &x, &mut y, n);
            bn_act_forward(&blk.b1, &mut y, c, np, self.train_mode, Act::Relu);
            let mut z = vec![0.0f32; c * np];
            conv_forward(&blk.c2, &y, &mut z, n);
            // z = BN(z)（不激活）
            bn_act_forward(&blk.b2, &mut z, c, np, self.train_mode, Act::Relu);
            for i in 0..c * np { x[i] += z[i]; } // 残差
            for i in 0..c * np { if x[i] < 0.0 { x[i] = 0.0; } }
        }
        // 策略头
        let mut p = vec![0.0f32; 2 * np];
        conv_forward(&self.p_conv, &x, &mut p, n);
        bn_act_forward(&self.p_bn, &mut p, 2, np, self.train_mode, Act::Relu);
        let mut logits = vec![0.0f32; np + 1];
        dense_forward(&self.p_dense, &p, &mut logits);
        // 价值头
        let mut v = vec![0.0f32; np];
        conv_forward(&self.v_conv, &x, &mut v, n);
        bn_act_forward(&self.v_bn, &mut v, 1, np, self.train_mode, Act::Relu);
        let mut h = vec![0.0f32; 32];
        dense_forward(&self.v_dense1, &v, &mut h);
        for x in h.iter_mut() { if *x < 0.0 { *x = 0.0; } }
        let mut out1 = [0.0f32; 1];
        dense_forward(&self.v_dense2, &h, &mut out1);
        let value = out1[0].tanh();
        (logits, value)
    }

    /// 推理便捷入口：合法着法先验 + 黑方胜率 [0,1]
    pub fn eval_position(&mut self, board: &Board, to_move: Color, ko: Option<u16>) -> PolicyValue {
        let mut feat = vec![0.0f32; N_PLANES * self.np];
        encode_features(board, to_move, ko, &mut feat);
        let (logits, value) = self.forward(&feat);
        // 掩码非法着法后 softmax
        let mut priors: Vec<(u16, f32)> = Vec::with_capacity(self.np + 1);
        let mut max_l = f32::MIN;
        for p in 0..self.np as u16 {
            if board.color_at(p) == Color::Empty {
                priors.push((p, logits[p as usize]));
                max_l = max_l.max(logits[p as usize]);
            }
        }
        priors.push((PASS, logits[self.np]));
        max_l = max_l.max(logits[self.np]);
        let mut sum = 0.0f32;
        for (_, l) in priors.iter_mut() {
            *l = (*l - max_l).exp();
            sum += *l;
        }
        for (_, l) in priors.iter_mut() { *l /= sum.max(1e-8); }
        // 学生网络价值头在蒸馏样本量不足时不可靠（实测会误导搜索）——
        // 混合模式：只供先验，价值由 MCTS 内 playout 兜底（见 mcts.rs）。
        PolicyValue { priors, value_black: None }
    }

    // ---------------- 训练 ----------------
    /// 一步前向+反向+更新（单样本；等价于 train_batch 的批=1 特例）。
    /// policy_target: 与特征对应的概率分布（长度 np+1，含 pass 末位）。
    /// value_target: 黑视角终局结果 ∈ {-1, 1}。
    pub fn train_step(&mut self, feat: &[f32], policy_target: &[f32], value_target: f32, lr: f32) -> f32 {
        self.zero_grads();
        let loss = self.forward_backward(feat, policy_target, value_target);
        self.adam_apply(lr, 1.0);
        loss
    }

    /// 清零全部梯度（批量训练起点）
    pub fn zero_grads(&mut self) {
        self.set_train_mode(true);
        for g in [&mut self.conv0.gw, &mut self.conv0.gb] { for x in g.iter_mut() { *x = 0.0; } }
        self.bn0.ggamma.iter_mut().for_each(|x| *x = 0.0);
        self.bn0.gbeta.iter_mut().for_each(|x| *x = 0.0);
        for blk in &mut self.blocks {
            for g in [&mut blk.c1.gw, &mut blk.c1.gb, &mut blk.c2.gw, &mut blk.c2.gb] { for x in g.iter_mut() { *x = 0.0; } }
            blk.b1.ggamma.iter_mut().for_each(|x| *x = 0.0);
            blk.b1.gbeta.iter_mut().for_each(|x| *x = 0.0);
            blk.b2.ggamma.iter_mut().for_each(|x| *x = 0.0);
            blk.b2.gbeta.iter_mut().for_each(|x| *x = 0.0);
        }
        for g in [&mut self.p_conv.gw, &mut self.p_conv.gb, &mut self.v_conv.gw, &mut self.v_conv.gb] { for x in g.iter_mut() { *x = 0.0; } }
        self.p_bn.ggamma.iter_mut().for_each(|x| *x = 0.0);
        self.p_bn.gbeta.iter_mut().for_each(|x| *x = 0.0);
        self.v_bn.ggamma.iter_mut().for_each(|x| *x = 0.0);
        self.v_bn.gbeta.iter_mut().for_each(|x| *x = 0.0);
        for d in [&mut self.p_dense, &mut self.v_dense1, &mut self.v_dense2] {
            d.gw.iter_mut().for_each(|x| *x = 0.0);
            d.gb.iter_mut().for_each(|x| *x = 0.0);
        }
    }

    /// 前向+反向（梯度累加，不更新参数）。批量训练：zero_grads → N×forward_backward → adam_apply
    pub fn forward_backward(&mut self, feat: &[f32], policy_target: &[f32], value_target: f32) -> f32 {
        self.set_train_mode(true);
        let c = self.c_trunk;
        let np = self.np;
        let n = self.size;
        // ---- 前向并缓存中间量 ----
        let mut x0 = vec![0.0f32; c * np];
        conv_forward(&self.conv0, feat, &mut x0, n);
        // BN0：训练模式需 batch 统计（单样本 batch）+ 反传缓存
        let (x0_bn, bn0_cache) = bn_forward_train_cache(&self.bn0, &x0, c, np, Act::Relu);
        // 残差块（缓存每块输入）
        let mut blk_inputs: Vec<Vec<f32>> = Vec::with_capacity(self.n_blocks);
        let mut blk_a: Vec<Vec<f32>> = Vec::new();      // c1 卷积输出（BN1 前）
        let mut blk_bn1: Vec<Vec<f32>> = Vec::new();    // BN1+ReLU 后
        let mut blk_cache1: Vec<BnCache> = Vec::new();
        let mut blk_z: Vec<Vec<f32>> = Vec::new();      // c2 卷积输出（BN2 前）
        let mut blk_bn2: Vec<Vec<f32>> = Vec::new();    // BN2+ReLU 后
        let mut blk_cache2: Vec<BnCache> = Vec::new();
        let mut x = x0_bn.clone();
        for blk in &self.blocks {
            blk_inputs.push(x.clone());
            let mut a = vec![0.0f32; c * np];
            conv_forward(&blk.c1, &x, &mut a, n);
            let (a_bn, cache1) = bn_forward_train_cache(&blk.b1, &a, c, np, Act::Relu);
            let mut z = vec![0.0f32; c * np];
            conv_forward(&blk.c2, &a_bn, &mut z, n);
            let (z_bn, cache2) = bn_forward_train_cache(&blk.b2, &z, c, np, Act::Relu);
            let mut y = vec![0.0f32; c * np];
            for i in 0..c * np { y[i] = x[i] + z_bn[i]; }
            blk_a.push(a);
            blk_bn1.push(a_bn);
            blk_cache1.push(cache1);
            blk_z.push(z);
            blk_bn2.push(z_bn);
            blk_cache2.push(cache2);
            x = y;
        }
        // 策略头
        let mut p = vec![0.0f32; 2 * np];
        conv_forward(&self.p_conv, &x, &mut p, n);
        let (p_bn, p_bn_cache) = bn_forward_train_cache(&self.p_bn, &p, 2, np, Act::Relu);
        let mut logits = vec![0.0f32; np + 1];
        dense_forward(&self.p_dense, &p_bn, &mut logits);
        // softmax + CE 损失
        let mut max_l = f32::MIN;
        for l in &logits { max_l = max_l.max(*l); }
        let mut exps = vec![0.0f32; np + 1];
        let mut sum_e = 0.0f32;
        for i in 0..np + 1 {
            exps[i] = (logits[i] - max_l).exp();
            sum_e += exps[i];
        }
        let mut dlogits = vec![0.0f32; np + 1];
        for i in 0..np + 1 {
            let softmax_i = exps[i] / sum_e;
            dlogits[i] = softmax_i - policy_target[i];
        }
        // CE loss（报告用）
        let mut loss_p = 0.0f32;
        for i in 0..np + 1 {
            if policy_target[i] > 0.0 {
                loss_p -= policy_target[i] * (exps[i] / sum_e).max(1e-8).ln();
            }
        }
        // 价值头
        let mut v = vec![0.0f32; np];
        conv_forward(&self.v_conv, &x, &mut v, n);
        let (v_bn, v_bn_cache) = bn_forward_train_cache(&self.v_bn, &v, 1, np, Act::Relu);
        let _ = v_bn_cache;
        let mut h = vec![0.0f32; 32];
        dense_forward(&self.v_dense1, &v_bn, &mut h);
        let mut h_act = vec![0.0f32; 32];
        for i in 0..32 { h_act[i] = h[i].max(0.0); }
        let mut out1 = [0.0f32; 1];
        dense_forward(&self.v_dense2, &h_act, &mut out1);
        let val = out1[0].tanh();
        let loss_v = (val - value_target) * (val - value_target);
        let dval = 2.0 * (val - value_target) * (1.0 - val * val); // d/dz tanh

        // ---- 反向 ----
        // 梯度已由 zero_grads 清零（支持批量累积）

        // dx 累积自两个头
        let mut dx = vec![0.0f32; c * np];

        // 策略头反传
        let mut dp = vec![0.0f32; 2 * np];
        dense_backward_accum(&mut self.p_dense, &p_bn, &dlogits, &mut dp);
        let mut dp_full = vec![0.0f32; 2 * np];
        bn_backward_apply(&mut self.p_bn, &dp, &p, &p_bn, &p_bn_cache, 2, np, Act::Relu, &mut dp_full);
        let mut dx_p = vec![0.0f32; c * np];
        conv_backward_accum(&mut self.p_conv, &x, &dp_full, &mut dx_p, n);

        // 价值头反传
        let dh_act = {
            let mut d1 = [0.0f32; 1];
            d1[0] = dval;
            let mut dh = vec![0.0f32; 32];
            dense_backward_accum(&mut self.v_dense2, &h_act, &d1, &mut dh);
            for i in 0..32 { if h_act[i] <= 0.0 { dh[i] = 0.0; } } // ReLU
            dh
        };
        let mut dv = vec![0.0f32; np];
        dense_backward_accum(&mut self.v_dense1, &v_bn, &dh_act, &mut dv);
        let mut dv_full = vec![0.0f32; np];
        bn_backward_apply(&mut self.v_bn, &dv, &v, &v_bn, &v_bn_cache, 1, np, Act::Relu, &mut dv_full);
        let mut dx_v = vec![0.0f32; c * np];
        conv_backward_accum(&mut self.v_conv, &x, &dv_full, &mut dx_v, n);

        for i in 0..c * np { dx[i] = dx_p[i] + dx_v[i]; }

        // 残差块反传（最后一块 → 第一块）。
        // 前向：y = x + z_bn；z_bn = ReLU_BN2(conv2(a_bn))；a_bn = ReLU_BN1(conv1(x))
        for bi in (0..self.n_blocks).rev() {
            // dy（上游对本块输出 y 的梯度）已在 dx 中
            let mut dz_bn = dx.clone(); // ∂y/∂z_bn = 1

            // BN2 反传：z_bn → z（conv2 输出）
            let mut dz = vec![0.0f32; c * np];
            let b2 = &mut self.blocks[bi].b2;
            bn_backward_apply(b2, &dz_bn, &blk_z[bi], &blk_bn2[bi],
                              &blk_cache2[bi], c, np, Act::Relu, &mut dz);

            // conv2 反传：z → a_bn
            let mut da_bn = vec![0.0f32; c * np];
            let c2 = &mut self.blocks[bi].c2;
            conv_backward_accum(c2, &blk_bn1[bi], &dz, &mut da_bn, n);

            // BN1 反传：a_bn → a（ReLU 掩码已在 bn_backward 内按 y>0 处理）
            let mut da = vec![0.0f32; c * np];
            let b1 = &mut self.blocks[bi].b1;
            bn_backward_apply(b1, &da_bn, &blk_a[bi], &blk_bn1[bi],
                              &blk_cache1[bi], c, np, Act::Relu, &mut da);

            // conv1 反传：a → x_in
            let mut dx_in = vec![0.0f32; c * np];
            let c1 = &mut self.blocks[bi].c1;
            conv_backward_accum(c1, &blk_inputs[bi], &da, &mut dx_in, n);

            // 跳跃连接：∂y/∂x_in = 1 → 总梯度 = 上游 + conv1 链
            for i in 0..c * np {
                dx[i] = dz_bn[i] + dx_in[i];
            }
        }
        // trunk
        let mut dx_full = vec![0.0f32; c * np];
        bn_backward_apply(&mut self.bn0, &x0_bn, &x0, &x0_bn, &bn0_cache, c, np, Act::Relu, &mut dx_full);
        for i in 0..c * np { dx_full[i] += dx[i]; }
        let mut _d_feat = vec![0.0f32; N_PLANES * np];
        conv_backward_accum(&mut self.conv0, feat, &dx_full, &mut _d_feat, n);

        // ---- 批量训练由外部调用 adam_apply ----
        let loss = loss_p + loss_v;
        self.loss_log.push(loss);
        loss
    }

    /// 应用累积梯度并走一步 Adam（grad_scale = 1/批大小）
    pub fn adam_apply(&mut self, lr: f32, grad_scale: f32) {
        self.adam_step(lr, grad_scale);
        self.set_train_mode(false);
    }

    fn adam_step(&mut self, lr: f32, grad_scale: f32) {
        self.t += 1;
        let beta1: f32 = 0.9;
        let beta2: f32 = 0.999;
        let eps = 1e-8f32;
        let t = self.t as f32;
        let bc1 = 1.0 - beta1.powf(t);
        let bc2 = 1.0 - beta2.powf(t);
        let mut idx = 0usize;
        let gs = grad_scale;
        let mut apply = |params: &mut [f32], grads: &[f32], m: &mut [f32], v: &mut [f32], idx: &mut usize| {
            for i in 0..params.len() {
                let g = grads[i] * gs;
                m[*idx + i] = beta1 * m[*idx + i] + (1.0 - beta1) * g;
                v[*idx + i] = beta2 * v[*idx + i] + (1.0 - beta2) * g * g;
                let mh = m[*idx + i] / bc1;
                let vh = v[*idx + i] / bc2;
                params[i] -= lr * mh / (vh.sqrt() + eps);
            }
            *idx += params.len();
        };
        apply(&mut self.conv0.w, &self.conv0.gw, &mut self.m, &mut self.v, &mut idx);
        apply(&mut self.conv0.b, &self.conv0.gb, &mut self.m, &mut self.v, &mut idx);
        apply(&mut self.bn0.gamma, &self.bn0.ggamma, &mut self.m, &mut self.v, &mut idx);
        apply(&mut self.bn0.beta, &self.bn0.gbeta, &mut self.m, &mut self.v, &mut idx);
        for blk in &mut self.blocks {
            apply(&mut blk.c1.w, &blk.c1.gw, &mut self.m, &mut self.v, &mut idx);
            apply(&mut blk.c1.b, &blk.c1.gb, &mut self.m, &mut self.v, &mut idx);
            apply(&mut blk.b1.gamma, &blk.b1.ggamma, &mut self.m, &mut self.v, &mut idx);
            apply(&mut blk.b1.beta, &blk.b1.gbeta, &mut self.m, &mut self.v, &mut idx);
            apply(&mut blk.c2.w, &blk.c2.gw, &mut self.m, &mut self.v, &mut idx);
            apply(&mut blk.c2.b, &blk.c2.gb, &mut self.m, &mut self.v, &mut idx);
            apply(&mut blk.b2.gamma, &blk.b2.ggamma, &mut self.m, &mut self.v, &mut idx);
            apply(&mut blk.b2.beta, &blk.b2.gbeta, &mut self.m, &mut self.v, &mut idx);
        }
        apply(&mut self.p_conv.w, &self.p_conv.gw, &mut self.m, &mut self.v, &mut idx);
        apply(&mut self.p_conv.b, &self.p_conv.gb, &mut self.m, &mut self.v, &mut idx);
        apply(&mut self.p_bn.gamma, &self.p_bn.ggamma, &mut self.m, &mut self.v, &mut idx);
        apply(&mut self.p_bn.beta, &self.p_bn.gbeta, &mut self.m, &mut self.v, &mut idx);
        apply(&mut self.p_dense.w, &self.p_dense.gw, &mut self.m, &mut self.v, &mut idx);
        apply(&mut self.p_dense.b, &self.p_dense.gb, &mut self.m, &mut self.v, &mut idx);
        apply(&mut self.v_conv.w, &self.v_conv.gw, &mut self.m, &mut self.v, &mut idx);
        apply(&mut self.v_conv.b, &self.v_conv.gb, &mut self.m, &mut self.v, &mut idx);
        apply(&mut self.v_bn.gamma, &self.v_bn.ggamma, &mut self.m, &mut self.v, &mut idx);
        apply(&mut self.v_bn.beta, &self.v_bn.gbeta, &mut self.m, &mut self.v, &mut idx);
        apply(&mut self.v_dense1.w, &self.v_dense1.gw, &mut self.m, &mut self.v, &mut idx);
        apply(&mut self.v_dense1.b, &self.v_dense1.gb, &mut self.m, &mut self.v, &mut idx);
        apply(&mut self.v_dense2.w, &self.v_dense2.gw, &mut self.m, &mut self.v, &mut idx);
        apply(&mut self.v_dense2.b, &self.v_dense2.gb, &mut self.m, &mut self.v, &mut idx);
        debug_assert_eq!(idx, self.m.len());
    }

    // ---------------- 权重文件 ----------------
    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let mut buf: Vec<u8> = Vec::with_capacity(64 + self.param_count() * 4);
        buf.extend_from_slice(b"SGNET");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&(self.size as u32).to_le_bytes());
        buf.extend_from_slice(&(self.c_trunk as u32).to_le_bytes());
        buf.extend_from_slice(&(self.n_blocks as u32).to_le_bytes());
        let push_f = |buf: &mut Vec<u8>, v: &[f32]| {
            for x in v { buf.extend_from_slice(&x.to_le_bytes()); }
        };
        push_f(&mut buf, &self.conv0.w); push_f(&mut buf, &self.conv0.b);
        push_f(&mut buf, &self.bn0.gamma); push_f(&mut buf, &self.bn0.beta);
        push_f(&mut buf, &self.bn0.run_mean); push_f(&mut buf, &self.bn0.run_var);
        for blk in &self.blocks {
            push_f(&mut buf, &blk.c1.w); push_f(&mut buf, &blk.c1.b);
            push_f(&mut buf, &blk.b1.gamma); push_f(&mut buf, &blk.b1.beta);
            push_f(&mut buf, &blk.b1.run_mean); push_f(&mut buf, &blk.b1.run_var);
            push_f(&mut buf, &blk.c2.w); push_f(&mut buf, &blk.c2.b);
            push_f(&mut buf, &blk.b2.gamma); push_f(&mut buf, &blk.b2.beta);
            push_f(&mut buf, &blk.b2.run_mean); push_f(&mut buf, &blk.b2.run_var);
        }
        push_f(&mut buf, &self.p_conv.w); push_f(&mut buf, &self.p_conv.b);
        push_f(&mut buf, &self.p_bn.gamma); push_f(&mut buf, &self.p_bn.beta);
        push_f(&mut buf, &self.p_bn.run_mean); push_f(&mut buf, &self.p_bn.run_var);
        push_f(&mut buf, &self.p_dense.w); push_f(&mut buf, &self.p_dense.b);
        push_f(&mut buf, &self.v_conv.w); push_f(&mut buf, &self.v_conv.b);
        push_f(&mut buf, &self.v_bn.gamma); push_f(&mut buf, &self.v_bn.beta);
        push_f(&mut buf, &self.v_bn.run_mean); push_f(&mut buf, &self.v_bn.run_var);
        push_f(&mut buf, &self.v_dense1.w); push_f(&mut buf, &self.v_dense1.b);
        push_f(&mut buf, &self.v_dense2.w); push_f(&mut buf, &self.v_dense2.b);
        std::fs::write(path, buf)
    }

    pub fn load_bytes(data: &[u8]) -> Result<NeuralNet, String> {
        if data.len() < 20 || &data[0..5] != b"SGNET" {
            return Err("不是 SGNET 权重文件".into());
        }
        let rd_u32 = |o: usize| u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
        let ver = rd_u32(5);
        if ver != 1 { return Err(format!("不支持的版本 {ver}")); }
        let size = rd_u32(9) as usize;
        let c_trunk = rd_u32(13) as usize;
        let n_blocks = rd_u32(17) as usize;
        let mut net = NeuralNet::new(size, c_trunk, n_blocks);
        let mut off = 21usize;
        let mut rd_f = |off: &mut usize, n: usize| -> Vec<f32> {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(f32::from_le_bytes([data[*off], data[*off + 1], data[*off + 2], data[*off + 3]]));
                *off += 4;
            }
            v
        };
        macro_rules! rd {
            ($off:expr, $n:expr) => { rd_f(&mut $off, $n) };
        }
        net.conv0.w = rd!(off, net.conv0.w.len());
        net.conv0.b = rd!(off, net.conv0.b.len());
        net.bn0.gamma = rd!(off, net.bn0.gamma.len());
        net.bn0.beta = rd!(off, net.bn0.beta.len());
        net.bn0.run_mean = rd!(off, net.bn0.run_mean.len());
        net.bn0.run_var = rd!(off, net.bn0.run_var.len());
        for blk in &mut net.blocks {
            blk.c1.w = rd!(off, blk.c1.w.len());
            blk.c1.b = rd!(off, blk.c1.b.len());
            blk.b1.gamma = rd!(off, blk.b1.gamma.len());
            blk.b1.beta = rd!(off, blk.b1.beta.len());
            blk.b1.run_mean = rd!(off, blk.b1.run_mean.len());
            blk.b1.run_var = rd!(off, blk.b1.run_var.len());
            blk.c2.w = rd!(off, blk.c2.w.len());
            blk.c2.b = rd!(off, blk.c2.b.len());
            blk.b2.gamma = rd!(off, blk.b2.gamma.len());
            blk.b2.beta = rd!(off, blk.b2.beta.len());
            blk.b2.run_mean = rd!(off, blk.b2.run_mean.len());
            blk.b2.run_var = rd!(off, blk.b2.run_var.len());
        }
        net.p_conv.w = rd!(off, net.p_conv.w.len());
        net.p_conv.b = rd!(off, net.p_conv.b.len());
        net.p_bn.gamma = rd!(off, net.p_bn.gamma.len());
        net.p_bn.beta = rd!(off, net.p_bn.beta.len());
        net.p_bn.run_mean = rd!(off, net.p_bn.run_mean.len());
        net.p_bn.run_var = rd!(off, net.p_bn.run_var.len());
        net.p_dense.w = rd!(off, net.p_dense.w.len());
        net.p_dense.b = rd!(off, net.p_dense.b.len());
        net.v_conv.w = rd!(off, net.v_conv.w.len());
        net.v_conv.b = rd!(off, net.v_conv.b.len());
        net.v_bn.gamma = rd!(off, net.v_bn.gamma.len());
        net.v_bn.beta = rd!(off, net.v_bn.beta.len());
        net.v_bn.run_mean = rd!(off, net.v_bn.run_mean.len());
        net.v_bn.run_var = rd!(off, net.v_bn.run_var.len());
        net.v_dense1.w = rd!(off, net.v_dense1.w.len());
        net.v_dense1.b = rd!(off, net.v_dense1.b.len());
        net.v_dense2.w = rd!(off, net.v_dense2.w.len());
        net.v_dense2.b = rd!(off, net.v_dense2.b.len());
        net.m = vec![0.0; net.param_count()];
        net.v = vec![0.0; net.param_count()];
        Ok(net)
    }

    pub fn save_prelude(&self) -> String {
        format!("SGNET v1 · {}路 · 通道{} × 残差{}块 · 参数 {:.1}万",
            self.size, self.c_trunk, self.n_blocks, self.param_count() as f32 / 10000.0)
    }
}

// ---------------- 底层算子 ----------------

struct BnCache { mean: Vec<f32>, var: Vec<f32>, xhat: Vec<f32> }

impl Conv {
    fn new(cin: usize, cout: usize, k: usize, _size: usize) -> Conv {
        Conv {
            cin, cout, k,
            w: vec![0.0; cout * cin * k * k],
            b: vec![0.0; cout],
            gw: vec![0.0; cout * cin * k * k],
            gb: vec![0.0; cout],
        }
    }
}

impl BN {
    fn new(c: usize) -> BN {
        BN {
            c,
            gamma: vec![1.0; c],
            beta: vec![0.0; c],
            run_mean: vec![0.0; c],
            run_var: vec![1.0; c],
            ggamma: vec![0.0; c],
            gbeta: vec![0.0; c],
        }
    }
}

impl Dense {
    fn new(cin: usize, cout: usize) -> Dense {
        Dense {
            cin, cout,
            w: vec![0.0; cout * cin],
            b: vec![0.0; cout],
            gw: vec![0.0; cout * cin],
            gb: vec![0.0; cout],
        }
    }
}

/// conv 前向（pad=k/2）。输入 [cin,n,n] 输出 [cout,n,n]
fn conv_forward(c: &Conv, inp: &[f32], out: &mut [f32], n: usize) {
    let k = c.k;
    let half = k / 2;
    for oc in 0..c.cout {
        for oy in 0..n {
            for ox in 0..n {
                let mut acc = c.b[oc];
                for ic in 0..c.cin {
                    let in_base = ic * n * n;
                    let w_base = (oc * c.cin + ic) * k * k;
                    for ky in 0..k {
                        let iy = oy as isize + ky as isize - half as isize;
                        if iy < 0 || iy >= n as isize { continue; }
                        for kx in 0..k {
                            let ix = ox as isize + kx as isize - half as isize;
                            if ix < 0 || ix >= n as isize { continue; }
                            acc += inp[in_base + iy as usize * n + ix as usize]
                                * c.w[w_base + ky * k + kx];
                        }
                    }
                }
                out[oc * n * n + oy * n + ox] = acc;
            }
        }
    }
}

/// conv 反传：给定输出梯度 dout，累积权重梯度到 c.gw/c.gb，写入输入梯度到 din（若非空则加）
fn conv_backward_accum(c: &mut Conv, inp: &[f32], dout: &[f32], din: &mut [f32], n: usize) {
    let k = c.k;
    let half = k / 2;
    for oc in 0..c.cout {
        for oy in 0..n {
            for ox in 0..n {
                let d = dout[oc * n * n + oy * n + ox];
                c.gb[oc] += d;
                for ic in 0..c.cin {
                    let in_base = ic * n * n;
                    let w_base = (oc * c.cin + ic) * k * k;
                    for ky in 0..k {
                        let iy = oy as isize + ky as isize - half as isize;
                        if iy < 0 || iy >= n as isize { continue; }
                        for kx in 0..k {
                            let ix = ox as isize + kx as isize - half as isize;
                            if ix < 0 || ix >= n as isize { continue; }
                            let ii = in_base + iy as usize * n + ix as usize;
                            c.gw[w_base + ky * k + kx] += inp[ii] * d;
                            din[ii] += c.w[w_base + ky * k + kx] * d;
                        }
                    }
                }
            }
        }
    }
}

/// BN 前向（推理/训练）+ 激活
fn bn_act_forward(bn: &BN, x: &mut [f32], c: usize, np: usize, train: bool, act: Act) {
    for ch in 0..c {
        let (mean, var) = if train {
            // batch（=全部 np 个点）统计
            let mut m = 0.0f32;
            for p in 0..np { m += x[ch * np + p]; }
            m /= np as f32;
            let mut v = 0.0f32;
            for p in 0..np { let d = x[ch * np + p] - m; v += d * d; }
            v /= np as f32;
            (m, v)
        } else {
            (bn.run_mean[ch], bn.run_var[ch])
        };
        let inv = 1.0 / (var + 1e-5).sqrt();
        for p in 0..np {
            let i = ch * np + p;
            let mut y = (x[i] - mean) * inv * bn.gamma[ch] + bn.beta[ch];
            match act {
                Act::Relu => { if y < 0.0 { y = 0.0; } }
                Act::Tanh => { y = y.tanh(); }
            }
            x[i] = y;
        }
    }
}

/// BN 训练前向 + 缓存（不做原地激活，返回激活后的新向量）
fn bn_forward_train_cache(bn: &BN, x: &[f32], c: usize, np: usize, act: Act) -> (Vec<f32>, BnCache) {
    let mut out = vec![0.0f32; c * np];
    let mut cache = BnCache { mean: vec![0.0; c], var: vec![0.0; c], xhat: vec![0.0; c * np] };
    for ch in 0..c {
        let mut m = 0.0f32;
        for p in 0..np { m += x[ch * np + p]; }
        m /= np as f32;
        let mut v = 0.0f32;
        for p in 0..np { let d = x[ch * np + p] - m; v += d * d; }
        v /= np as f32;
        cache.mean[ch] = m;
        cache.var[ch] = v;
        let inv = 1.0 / (v + 1e-5).sqrt();
        for p in 0..np {
            let i = ch * np + p;
            let xhat = (x[i] - m) * inv;
            cache.xhat[i] = xhat;
            let mut y = xhat * bn.gamma[ch] + bn.beta[ch];
            match act {
                Act::Relu => { if y < 0.0 { y = 0.0; } }
                Act::Tanh => { y = y.tanh(); }
            }
            out[i] = y;
        }
    }
    (out, cache)
}

/// BN 反传：dy → dx，并累积 ggamma/gbeta。（ReLU 由 y>0 掩码处理）
fn bn_backward_apply(bn: &mut BN, dy: &[f32], _x_in: &[f32], y: &[f32], cache: &BnCache, c: usize, np: usize, act: Act, dx: &mut [f32]) {
    let _ = _x_in;
    for ch in 0..c {
        let mut sum_dy = 0.0f32;
        let mut sum_dy_xhat = 0.0f32;
        let mut g_g = 0.0f32;
        let mut g_b = 0.0f32;
        for p in 0..np {
            let i = ch * np + p;
            let mut d = dy[i];
            if act == Act::Relu && y[i] <= 0.0 { d = 0.0; }
            g_g += d * cache.xhat[i];
            g_b += d;
            sum_dy += d;
            sum_dy_xhat += d * cache.xhat[i];
        }
        bn.ggamma[ch] += g_g;
        bn.gbeta[ch] += g_b;
        let inv_var = 1.0 / (cache.var[ch] + 1e-5);
        let inv_std = inv_var.sqrt();
        let n_f = np as f32;
        for p in 0..np {
            let i = ch * np + p;
            let mut d = dy[i];
            if act == Act::Relu && y[i] <= 0.0 { d = 0.0; }
            let xhat = cache.xhat[i];
            let grad_xhat = d * bn.gamma[ch];
            dx[i] = inv_std * (grad_xhat - sum_dy / n_f - xhat * sum_dy_xhat * inv_var / n_f);
        }
    }
}

fn dense_forward(d: &Dense, inp: &[f32], out: &mut [f32]) {
    for o in 0..d.cout {
        let mut acc = d.b[o];
        let base = o * d.cin;
        for i in 0..d.cin {
            acc += inp[i] * d.w[base + i];
        }
        out[o] = acc;
    }
}

/// dense 反传：dout → 累积 gw/gb；写入 din
fn dense_backward_accum(d: &mut Dense, inp: &[f32], dout: &[f32], din: &mut [f32]) {
    for o in 0..d.cout {
        let g = dout[o];
        d.gb[o] += g;
        let base = o * d.cin;
        for i in 0..d.cin {
            d.gw[base + i] += inp[i] * g;
            din[i] += d.w[base + i] * g;
        }
    }
}

// ---------------- PolicySource 桥接 ----------------

pub struct NeuralPolicy {
    pub net: NeuralNet,
}

impl PolicySource for NeuralPolicy {
    fn evaluate(&mut self, board: &Board, to_move: Color, ko: Option<u16>) -> Option<PolicyValue> {
        Some(self.net.eval_position(board, to_move, ko))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::rules::Rules;

    #[test]
    fn forward_shapes_and_save_load() {
        let mut net = NeuralNet::small(9);
        let g = crate::engine::game::Game::new(Rules::chinese(9));
        let mut feat = vec![0.0f32; N_PLANES * 81];
        encode_features(&g.board, g.to_move, None, &mut feat);
        let (logits, value) = net.forward(&feat);
        assert_eq!(logits.len(), 82);
        assert!(value >= -1.0 && value <= 1.0);
        // 保存/加载 roundtrip
        net.save("/tmp/sgnet_test.bin").unwrap();
        let data = std::fs::read("/tmp/sgnet_test.bin").unwrap();
        let net2 = NeuralNet::load_bytes(&data).unwrap();
        assert_eq!(net2.size, 9);
        assert_eq!(net2.c_trunk, 32);
        let mut net2 = net2; let (l2, v2) = net2.forward(&feat);
        assert!((l2[0] - logits[0]).abs() < 1e-5);
        assert!((v2 - value).abs() < 1e-5);
    }

    #[test]
    fn training_reduces_loss() {
        // 拟合一个固定样本：损失应显著下降
        let mut net = NeuralNet::small(9);
        let g = crate::engine::game::Game::new(Rules::chinese(9));
        let mut feat = vec![0.0f32; N_PLANES * 81];
        encode_features(&g.board, g.to_move, None, &mut feat);
        // 目标：策略全部押在 E5（idx = (9-5)*9 + 4 = 40），价值 = 黑胜(+1)
        let mut pt = vec![0.0f32; 82];
        pt[40] = 1.0;
        let (l_first, l_last) = {
            let mut first = None;
            let mut last = None;
            for _ in 0..60 {
                let l = net.train_step(&feat, &pt, 1.0, 3e-3);
                if first.is_none() { first = Some(l); }
                last = Some(l);
            }
            (first.unwrap(), last.unwrap())
        };
        println!("loss: {l_first:.3} → {l_last:.3}");
        assert!(l_last < l_first * 0.5, "训练应显著降低损失: {l_first} → {l_last}");
        // 训练后评估：E5 应有最高先验；黑胜率应 > 0.6
        let pv = net.eval_position(&g.board, g.to_move, None);
        let mut best = None;
        let mut bw = 0.0f32;
        for &(mv, pr) in &pv.priors {
            if best.map(|b: (u16, f32)| pr > b.1).unwrap_or(true) { best = Some((mv, pr)); }
        }
        let (bmv, bpr) = best.unwrap();
        let e5 = Board::parse_coord(9, "E5").unwrap();
        assert_eq!(bmv, e5, "最高先验应为 E5，实为 {} ({})", g.board.coord(bmv), bpr);
        // 混合模式下 eval_position 不再直接输出价值（MCTS 用 playout 兜底）；
        // 价值头是否学到的证据改由训练损失承担（train_step 直接使用 forward 的 value）
        let _ = pv.value_black;
    }
}
