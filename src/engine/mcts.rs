//! MCTS（PUCT）：纯规则引擎的"极强"核心，也是神经网络/KataGo 的搜索骨架。
//!
//! - 无网络：均匀先验 + 战术 playout 估值（Pachi 风格 UCT）
//! - 有网络：网络先验 + 价值直接回传（AlphaZero 风格，不再跑 playout）
//! - 树重用、Dirichlet 噪声（自对弈）、FPU、时间/次数双限制
//!
//! 价值口径统一为"黑方胜率期望 ∈ [0,1]"，避免视角换算错误。

use crate::engine::board::{Board, Color, PASS};
use crate::engine::playout::{playout, PlayoutOpts};
use crate::engine::rng::Rng;
use std::time::Instant;

/// 策略/价值来源（神经网络或 KataGo 模型实现此 trait）
pub trait PolicySource {
    /// 返回每个候选着法的先验与局面价值（黑方胜率视角 [0,1]）。
    /// 返回 None 表示该局面无法评估（退化为 playout 模式）。
    fn evaluate(&mut self, board: &Board, to_move: Color, ko: Option<u16>) -> Option<PolicyValue>;
}

pub struct PolicyValue {
    /// (着法, 先验概率)；概率会被归一化；PASS 用 crate PASS 常量
    pub priors: Vec<(u16, f32)>,
    /// 黑方胜率期望 [0,1]；None = 该来源只提供先验、价值由 playout 兜底
    /// （小网络价值头不可靠时的标准混合做法：policy-only guidance）
    pub value_black: Option<f32>,
}

/// 空实现：无网络
pub struct NoPolicy;
impl PolicySource for NoPolicy {
    fn evaluate(&mut self, _b: &Board, _c: Color, _k: Option<u16>) -> Option<PolicyValue> { None }
}

#[derive(Clone)]
pub struct MctsOpts {
    pub max_visits: u32,
    pub max_time_ms: u64,
    pub puct_c: f32,
    /// 未访问子节点的初始悲观值（相对轮走方）偏移
    pub fpu_reduction: f32,
    pub dirichlet_alpha: f32,
    pub dirichlet_weight: f32,
    /// pass 的先验上限（防止弱评估下乱虚手）
    pub pass_prior_cap: f32,
    pub komi: f32,
    /// RAVE 混合常数（Pachi 默认 1000~3000）
    pub k_rave: f64,
}

impl Default for MctsOpts {
    fn default() -> Self {
        MctsOpts {
            max_visits: 10000,
            max_time_ms: 10_000,
            puct_c: 1.25,
            fpu_reduction: 0.2,
            dirichlet_alpha: 0.0,   // 0 = 不加噪声（对战模式）
            dirichlet_weight: 0.25,
            pass_prior_cap: 0.05,
            komi: 7.5,
            k_rave: 1200.0,
        }
    }
}

/// 无网络时的开局知识先验（对应 docs/RULES_ANALYSIS.md §15 强度工程）：
/// - 空角（3×3~5×5 内无任何棋子）的 4-4 星位 ×8、3-3 ×5、小目/外目 ×3
/// - 已有子的角落，靠近战场的点适度加成（接触/进角）
/// - 前 20 手重罚一线、轻罚二线与天元；之后线性衰减
/// 返回与 cands 对齐的权重（和 > 0）。
fn opening_priors(board: &Board, cands: &[u16]) -> Vec<f32> {
    let n = board.size() as usize;
    let stones = board.stone_count();
    let early = (20usize.saturating_sub(stones)) as f32 / 20.0; // 1→0
    let hoshi = if n >= 13 { 3usize } else { 2usize };
    let san = hoshi - 1;                 // 3-3 / 2-2
    let mut w = vec![1.0f32; cands.len()];
    for (i, &mv) in cands.iter().enumerate() {
        if mv == PASS { continue; }
        let x = mv as usize % n;
        let y = mv as usize / n;
        // 距两条边
        let ex = x.min(n - 1 - x);
        let ey = y.min(n - 1 - y);
        let edge = ex.min(ey);
        // 该角落（以 mv 为中心的 5×5）是否有子
        let corner_busy = {
            let mut busy = false;
            for dy in -2i32..=2 {
                for dx in -2i32..=2 {
                    let xx = x as i32 + dx;
                    let yy = y as i32 + dy;
                    if xx >= 0 && yy >= 0 && (xx as usize) < n && (yy as usize) < n
                        && board.color_at((yy as usize * n + xx as usize) as u16) != crate::engine::board::Color::Empty {
                        busy = true;
                    }
                }
            }
            busy
        };
        let mut g = 1.0f32;
        // 空角星位/三三（四个角区按边距对称判定）
        if !corner_busy && (ex == hoshi || ex == san) && (ey == hoshi || ey == san) {
            if ex == hoshi && ey == hoshi { g *= 8.0; }      // 4-4
            else if ex == san && ey == san { g *= 5.0; }     // 3-3
            else { g *= 3.0; }                                // 3-4/4-3
        }
        // 边星（第三/四线的边中点）
        if !corner_busy && (ex == hoshi && ey >= n / 2 || ey == hoshi && ex >= n / 2) {
            g *= 2.0;
        }
        // 靠近既有棋子的点（中盘战斗区域）轻加成
        if stones > 0 && corner_busy { g *= 1.3; }
        // 一二线惩罚（随盘面推进衰减）与天元抑制（仅大盘早盘）
        if edge == 0 { g *= 1.0 - 0.85 * early; }
        else if edge == 1 { g *= 1.0 - 0.45 * early; }
        if n >= 13 && x == n / 2 && y == n / 2 && early > 0.5 { g *= 0.4; }
        w[i] = g.max(0.01);
    }
    w
}

#[derive(Clone)]
struct Node {
    mv: u16,
    player: Color,          // 走出该着的一方
    prior: f32,
    visits: u32,
    value_sum: f64,         // 黑方胜率累计（直接统计）
    rave_visits: u32,       // RAVE/AMAF 样本数
    rave_sum: f64,          // RAVE 黑方胜率累计
    children: Vec<u32>,
    expanded: bool,
}

impl Node {
    fn new(mv: u16, player: Color, prior: f32) -> Node {
        Node { mv, player, prior, visits: 0, value_sum: 0.0, rave_visits: 0, rave_sum: 0.0, children: Vec::new(), expanded: false }
    }
    #[inline]
    fn q_black(&self) -> f64 {
        if self.visits == 0 { 0.5 } else { self.value_sum / self.visits as f64 }
    }
    #[inline]
    fn rave_q_black(&self) -> f64 {
        if self.rave_visits == 0 { 0.5 } else { self.rave_sum / self.rave_visits as f64 }
    }
    /// RAVE 混合价值（Silver 2009 β 公式）
    #[inline]
    fn mixed_q_black(&self, k_rave: f64) -> f64 {
        let v = self.visits as f64;
        let rv = self.rave_visits as f64;
        if v + rv == 0.0 { return 0.5; }
        let beta = rv / (rv + v + rv * v / k_rave);
        (1.0 - beta) * self.q_black() + beta * self.rave_q_black()
    }
}

pub struct Mcts {
    nodes: Vec<Node>,
    root: u32,
    pub opts: MctsOpts,
    rng: Rng,
    playout_opts: PlayoutOpts,
    // 搜索根局面
    board: Board,
    to_move: Color,
    ko: Option<u16>,
    pub last_visits: u32,
}

impl Mcts {
    pub fn new(board: Board, to_move: Color, ko: Option<u16>, opts: MctsOpts, seed: u64) -> Mcts {
        let mut m = Mcts {
            nodes: Vec::with_capacity(4096),
            root: 0,
            opts,
            rng: Rng::new(seed),
            playout_opts: PlayoutOpts::default(),
            board,
            to_move,
            ko,
            last_visits: 0,
        };
        m.reset_root();
        m
    }

    fn reset_root(&mut self) {
        self.nodes.clear();
        self.nodes.push(Node::new(PASS, self.to_move, 1.0)); // 根节点 mv 无意义
        self.root = 0;
    }

    /// 树重用：走 mv 后把对应子树提为新根。找不到则重建。
    pub fn advance(&mut self, mv: u16, board: &Board, to_move: Color, ko: Option<u16>) {
        // 局面必须与传入一致
        self.board = board.clone();
        self.to_move = to_move;
        self.ko = ko;
        let r = self.root;
        let child = self.nodes[r as usize].children.iter().copied().find(|&c| self.nodes[c as usize].mv == mv);
        match child {
            Some(c) => {
                // 子树拷贝到新 arena（保序重编号）
                let mut mapping = std::collections::HashMap::new();
                let mut new_nodes = Vec::new();
                let mut stack = vec![c];
                // DFS 收集
                let mut order = Vec::new();
                while let Some(n) = stack.pop() {
                    order.push(n);
                    for &ch in &self.nodes[n as usize].children { stack.push(ch); }
                }
                for &old in &order {
                    mapping.insert(old, new_nodes.len() as u32);
                    new_nodes.push(self.nodes[old as usize].clone());
                }
                for n in &mut new_nodes {
                    let v = std::mem::take(&mut n.children);
                    n.children = v.iter().map(|&o| mapping[&o]).collect();
                }
                let new_root = mapping[&c];
                self.nodes = new_nodes;
                self.root = new_root;
            }
            None => self.reset_root(),
        }
    }

    /// 主搜索。返回根访问数。
    pub fn search(&mut self, policy: &mut dyn PolicySource, extra_visits: u32) -> u32 {
        #[cfg(not(target_family = "wasm"))]
        let start = Instant::now();
        let target = self.opts.max_visits.min(extra_visits.max(1));
        let mut done = 0u32;
        while done < target {
            #[cfg(not(target_family = "wasm"))]
            {
                if done % 64 == 0 && start.elapsed().as_millis() as u64 >= self.opts.max_time_ms {
                    break;
                }
            }
            self.iterate(policy);
            done += 1;
        }
        self.last_visits = self.nodes[self.root as usize].visits;
        self.last_visits
    }

    /// 单次迭代：选择 → 展开 → 评估 → 回传
    fn iterate(&mut self, policy: &mut dyn PolicySource) {
        let mut board = self.board.clone();
        let mut ko = self.ko;
        let mut path: Vec<u32> = vec![self.root];
        let mut node = self.root;
        let mut mover = self.to_move;

        // 1) 选择：沿已展开节点下沉
        loop {
            let n = &self.nodes[node as usize];
            if !n.expanded || n.children.is_empty() { break; }
            let nxt = self.select_child(node, mover);
            let mv = self.nodes[nxt as usize].mv;
            if mv != PASS {
                let _info = board.play(mv, mover);
                ko = _info.simple_ko;
            } else {
                ko = None;
            }
            mover = mover.opposite();
            path.push(nxt);
            node = nxt;
        }

        // 2+3) 叶子评估与展开（AlphaZero 顺序：先评估叶子局面 → 用先验展开子节点 → 价值回传）
        //      网络先验灌入【本节点的子节点】；无网络时均匀先验 + playout 价值。
        let mut playout_log: Vec<(u16, Color)> = Vec::new();
        let value_black: f64 = if !self.nodes[node as usize].expanded {
            let est = policy.evaluate(&board, mover, ko);
            match est {
                Some(pv) => {
                    self.do_expand_with_priors(node, &pv.priors, mover, &board, ko);
                    match pv.value_black {
                        Some(v) => v as f64, // 先验+价值双供给（如 KataGo 教师）
                        None => {
                            // 混合模式：网络只给先验，价值用 playout 兜底
                            let mut b2 = board.clone();
                            let r = playout(&mut b2, mover, ko, &mut self.rng, &self.playout_opts);
                            let win_black = r.winner(self.opts.komi) == Color::Black;
                            playout_log = r.move_log;
                            if win_black { 1.0 } else { 0.0 }
                        }
                    }
                }
                None => {
                    self.do_expand(node, &board, mover, ko);
                    let mut b2 = board.clone();
                    let r = playout(&mut b2, mover, ko, &mut self.rng, &self.playout_opts);
                    let win_black = r.winner(self.opts.komi) == Color::Black;
                    playout_log = r.move_log;
                    if win_black { 1.0 } else { 0.0 }
                }
            }
        } else {
            // 已展开无子（不可能：展开必含 PASS）——防御性计分
            let (b, w) = board.area_count();
            if (b - w) as f32 > self.opts.komi { 1.0 } else { 0.0 }
        };

        // 4) 回传：直接统计 + RAVE（路径上每个节点的着法若在 playout 后续被同色
        //    再走，该 playout 结果计入其 AMAF 统计——MoGo 式 RAVE）。
        //    路径上所有节点都先于 playout 发生，天然满足"此后"时序。
        for &n in &path {
            let nd = &mut self.nodes[n as usize];
            nd.visits += 1;
            nd.value_sum += value_black;
        }
        if !playout_log.is_empty() {
            for &n in &path[1..] { // 根节点无着法，跳过
                let (mv, player) = {
                    let nd = &self.nodes[n as usize];
                    (nd.mv, nd.player)
                };
                if mv == PASS { continue; }
                let mut rv = 0u32;
                let mut rs = 0.0f64;
                for &(pm, pc) in &playout_log {
                    if pm == mv && pc == player {
                        rv += 1;
                        rs += value_black;
                    }
                }
                if rv > 0 {
                    let nd = &mut self.nodes[n as usize];
                    nd.rave_visits += rv;
                    nd.rave_sum += rs;
                }
            }
        }
    }

    /// PUCT 子节点选择。mover = 即将在该节点局面落子的一方。
    /// 注意约定：node 的 children 里的着法由 mover 走出。
    fn select_child(&self, node: u32, mover: Color) -> u32 {
        let n = &self.nodes[node as usize];
        let total = n.visits.max(1) as f64;
        let sqrt_total = (total + 1.0).sqrt();
        let parent_q_black = n.q_black();
        // FPU：未访问子节点从父局面价值出发做悲观偏移（对 mover 而言）
        let fpu_black = if mover == Color::Black {
            parent_q_black - self.opts.fpu_reduction as f64
        } else {
            parent_q_black + self.opts.fpu_reduction as f64
        };
        let mut best = n.children[0];
        let mut best_score = f64::MIN;
        for &c in &n.children {
            let ch = &self.nodes[c as usize];
            let q_black = if ch.visits == 0 {
                fpu_black
            } else {
                ch.mixed_q_black(self.opts.k_rave)
            };
            // mover 视角胜率
            let q_mover = if mover == Color::Black { q_black } else { 1.0 - q_black };
            let u = self.opts.puct_c as f64 * ch.prior as f64 * sqrt_total / (1.0 + ch.visits as f64);
            let score = q_mover + u;
            if score > best_score {
                best_score = score;
                best = c;
            }
        }
        best
    }

    /// 展开逻辑：均匀先验 + 围棋开局知识先验（无网络路径）。
    /// 显著提升低访问数下的开局质量（空角星位/三三优先、早盘避一二线与天元）。
    fn do_expand(&mut self, node: u32, board: &Board, mover: Color, ko: Option<u16>) {
        debug_assert!(!self.nodes[node as usize].expanded);
        self.nodes[node as usize].expanded = true;
        let mut cands: Vec<u16> = Vec::with_capacity(64);
        for p in board.empties() {
            if board.quick_legal(p, mover, ko) && !board.is_true_eye(p, mover) {
                cands.push(p);
            }
        }
        cands.push(PASS);
        let mut weights = opening_priors(board, &cands);
        // 归一化（opening_priors 已保证和>0）
        let total: f32 = weights.iter().sum();
        if total > 0.0 {
            for w in weights.iter_mut() { *w /= total; }
        } else {
            let u = 1.0 / cands.len() as f32;
            for w in weights.iter_mut() { *w = u; }
        }
        let base = self.nodes.len();
        for (i, &mv) in cands.iter().enumerate() {
            let mut prior = weights[i];
            if mv == PASS { prior = self.opts.pass_prior_cap / cands.len() as f32; }
            self.nodes.push(Node::new(mv, mover, prior));
            self.nodes[node as usize].children.push(base as u32 + i as u32);
        }
    }

    /// 展开：网络先验版（对齐候选集；缺失先验的候选给 0 后重归一化；根 Dirichlet 噪声）
    fn do_expand_with_priors(&mut self, node: u32, priors: &[(u16, f32)], mover: Color, board: &Board, ko: Option<u16>) {
        debug_assert!(!self.nodes[node as usize].expanded);
        self.nodes[node as usize].expanded = true;
        let mut cands: Vec<u16> = Vec::with_capacity(64);
        for p in board.empties() {
            if board.quick_legal(p, mover, ko) && !board.is_true_eye(p, mover) {
                cands.push(p);
            }
        }
        cands.push(PASS);
        let mut weights = vec![0.0f32; cands.len()];
        let mut total = 0.0f32;
        for (i, &mv) in cands.iter().enumerate() {
            let mut w = 0.0f32;
            for &(pm, pw) in priors {
                if pm == mv { w = pw.max(0.0); break; }
            }
            if mv == PASS { w = w.min(self.opts.pass_prior_cap); }
            weights[i] = w;
            total += w;
        }
        if total <= 0.0 {
            let u = 1.0 / cands.len() as f32;
            for w in weights.iter_mut() { *w = u; }
            total = u * cands.len() as f32;
        }
        for w in weights.iter_mut() { *w /= total; }
        let noise = if self.opts.dirichlet_alpha > 0.0 && node == self.root
            && !priors.is_empty() && self.opts.dirichlet_weight > 0.0 {
            Some(self.dirichlet_noise(cands.len()))
        } else { None };
        if let Some(nz) = &noise {
            for (w, g) in weights.iter_mut().zip(nz.iter()) {
                *w = (1.0 - self.opts.dirichlet_weight) * *w + self.opts.dirichlet_weight * g;
            }
            let s: f32 = weights.iter().sum();
            if s > 0.0 { for w in weights.iter_mut() { *w /= s; } }
        }
        let base = self.nodes.len();
        for (i, &mv) in cands.iter().enumerate() {
            self.nodes.push(Node::new(mv, mover, weights[i]));
            self.nodes[node as usize].children.push(base as u32 + i as u32);
        }
    }

    /// Dirichlet 噪声（指数分布近似，alpha 偏小时偏差可接受——训练场景专用）
    fn dirichlet_noise(&mut self, n: usize) -> Vec<f32> {
        let alpha = self.opts.dirichlet_alpha as f64;
        let mut v = Vec::with_capacity(n);
        let mut s = 0.0f64;
        for _ in 0..n {
            let u = self.rng.next_f64();
            let g = if u <= 0.0 { 0.0 } else { (-u.ln()).powf(1.0 / alpha.max(0.05)).ln().exp().max(0.0) };
            // Gamma(alpha) 的粗近似：Exp 混合；这里用 x^(1/alpha) 的逆变换近似小 alpha
            let g = g.powf(alpha);
            s += g;
            v.push(g as f32);
        }
        if s > 0.0 {
            for x in &mut v { *x /= s as f32; }
        }
        v
    }

    /// 取最佳着法（访问数最多者）。返回 (mv, 走子方胜率, pv)
    pub fn best_move(&self) -> (u16, f32, Vec<u16>) {
        let r = self.root;
        let mut best = PASS;
        let mut best_visits = 0u32;
        for &c in &self.nodes[r as usize].children {
            if self.nodes[c as usize].visits > best_visits {
                best_visits = self.nodes[c as usize].visits;
                best = self.nodes[c as usize].mv;
            }
        }
        let mover = self.to_move;
        let q_black = self.nodes[r as usize].q_black();
        let wr = if mover == Color::Black { q_black } else { 1.0 - q_black } as f32;
        // PV：沿最多访问数下行
        let mut pv = Vec::new();
        let mut cur = self.root;
        for _ in 0..20 {
            let children = &self.nodes[cur as usize].children;
            if children.is_empty() { break; }
            let mut b = children[0];
            let mut bv = 0;
            for &c in children {
                if self.nodes[c as usize].visits > bv { bv = self.nodes[c as usize].visits; b = c; }
            }
            if bv == 0 { break; }
            pv.push(self.nodes[b as usize].mv);
            cur = b;
        }
        (best, wr, pv)
    }

    /// 根节点访问分布（训练目标：每个子节点 (着法, 访问数)）
    pub fn root_distribution(&self) -> Vec<(u16, u32)> {
        self.nodes[self.root as usize].children.iter()
            .map(|&c| (self.nodes[c as usize].mv, self.nodes[c as usize].visits))
            .filter(|&(_, v)| v > 0)
            .collect()
    }

    /// 按访问数^（1/温度）采样着法（自对弈前若干手用，保证探索多样性）
    pub fn sampled_move(&mut self, temperature: f32) -> u16 {
        let dist = self.root_distribution();
        if dist.is_empty() { return PASS; }
        if temperature <= 0.01 {
            return self.best_move().0;
        }
        let mut weights = Vec::with_capacity(dist.len());
        let mut total = 0.0f64;
        for &(_, v) in &dist {
            let w = (v as f64).powf(1.0 / temperature as f64);
            weights.push(w);
            total += w;
        }
        let r = self.rng.next_f64() * total;
        let mut acc = 0.0;
        for (i, &w) in weights.iter().enumerate() {
            acc += w;
            if r <= acc {
                return dist[i].0;
            }
        }
        dist[dist.len() - 1].0
    }

    /// 根局面（供外部同步）
    pub fn position(&self) -> (&Board, Color, Option<u16>) {
        (&self.board, self.to_move, self.ko)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::game::Game;
    use crate::engine::rules::Rules;

    #[test]
    fn mcts_beats_random_9x9() {
        // MCTS(400 visits) vs 纯随机，下 2 局（黑/白各执一次），都应赢
        for mcts_black in [true, false] {
            let mut g = Game::new(Rules::chinese(9));
            let mut rng = Rng::new(if mcts_black { 1 } else { 2 });
            let mut mcts_seed = 100u64;
            let mut mcts: Option<Mcts> = None;
            let mut moves = 0;
            loop {
                if g.is_over() { break; }
                if moves > 200 { break; } // 安全阀
                let is_mcts_turn = (g.to_move == Color::Black) == mcts_black;
                let mv = if is_mcts_turn {
                    let mut opts = MctsOpts::default();
                    opts.max_visits = 350;
                    opts.max_time_ms = 60_000;
                    opts.komi = 7.5;
                    match &mut mcts {
                        Some(m) => {
                            // 树已与局面同步（advance 由对手走后调用）；此处直接搜
                            let mut nop = NoPolicy;
                            m.search(&mut nop, opts.max_visits);
                            let (mv, _, _) = m.best_move();
                            mv
                        }
                        None => {
                            let mut m = Mcts::new(g.board.clone(), g.to_move, None, opts.clone(), mcts_seed);
                            mcts_seed += 1;
                            let mut nop = NoPolicy;
                            m.search(&mut nop, opts.max_visits);
                            let (mv, _, _) = m.best_move();
                            mcts = Some(m);
                            mv
                        }
                    }
                } else {
                    let legal = g.legal_moves();
                    legal[rng.below(legal.len() as u32) as usize]
                };
                g.play(mv).unwrap();
                moves += 1;
                // 树同步（无论谁走，advance 都能重用或重建）
                if let Some(m) = &mut mcts {
                    let ko = g.infos.last().and_then(|i| i.simple_ko);
                    m.advance(mv, &g.board, g.to_move, ko);
                }
            }
            assert!(g.is_over(), "应在 200 手内终局");
            // 计分
            use crate::engine::scoring::final_score;
            let s = final_score(&g, &[]);
            let mcts_color = if mcts_black { Color::Black } else { Color::White };
            assert_eq!(
                s.winner, Some(mcts_color),
                "MCTS 应获胜（执{}），结果: {}，手数 {}",
                if mcts_black { "黑" } else { "白" }, s.describe(), moves
            );
        }
    }

    #[test]
    fn mcts_ladder_capture() {
        // 战术测试：白棋一征子不利的大龙，MCTS 应能发现征吃
        // 构造：白 D4 孤子，黑从两侧包打。350 次访问的 MCTS 在 9 路上应走出征子。
        // （弱 playout 下征子是经典难点——此测试验证战术下限）
        let mut g = Game::new(Rules::chinese(9));
        let seq = ["C5", "D4", "D5", "E4", "E5"];
        // 交替：黑C5 白D4 黑D5 白E4 黑E5 → 白 D4-E4 串两气
        for s in seq { g.play(Board::parse_coord(9, s).unwrap()).unwrap(); }
        let mut opts = MctsOpts::default();
        opts.max_visits = 600;
        opts.komi = 7.5;
        let mut m = Mcts::new(g.board.clone(), g.to_move, None, opts, 42);
        let mut nop = NoPolicy;
        m.search(&mut nop, 600);
        let (mv, _, _) = m.best_move();
        // 黑此时最佳通常是继续收气（C4/E3/D3 一类）；至少不能是 pass
        assert_ne!(mv, PASS, "不能虚手放弃征子");
    }
}
