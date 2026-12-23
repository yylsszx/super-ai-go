//! 随机 playout（蒙特卡洛模拟）：Tromp-Taylor 内部计分 + 真眼过滤 + 慈悲规则。
//!
//! 设计（对应 RULES_ANALYSIS §9.5）：playout 是死子估计与 MCTS 价值来源。
//! 着法均匀随机，但绝不填自己的真眼（否则模拟质量崩溃——MoGo 经验）。
//! 劫用简单劫点跟踪（Pachi 同款约定，playout 内不做超劫——概率上循环极罕见，
//! 且 move cap 兜底保证终止）。

use crate::engine::board::{Board, Color, PASS};
use crate::engine::rng::Rng;

#[derive(Clone, Debug)]
pub struct PlayoutResult {
    /// 黑方面积 − 白方面积（不含贴目；调用方加 komi）
    pub raw_score: i32,
    /// 最终盘面归属快照（0=空 1=黑 2=白），供 ownership 统计
    pub final_stones: [u8; crate::engine::board::MAX_P],
    pub moves_played: u32,
    /// (着法, 走子方) 序列——RAVE/AMAF 统计用
    pub move_log: Vec<(u16, Color)>,
}

impl PlayoutResult {
    /// 含贴目后的胜者
    pub fn winner(&self, komi: f32) -> Color {
        if (self.raw_score as f32) > komi { Color::Black } else { Color::White }
    }
    /// 含贴目后的目差（黑视角）
    pub fn score_with_komi(&self, komi: f32) -> f32 {
        self.raw_score as f32 - komi
    }
}

pub struct PlayoutOpts {
    /// 手数上限（默认 3×盘点数）
    pub max_moves: u32,
    /// 慈悲规则：面积差超过 盘点数×此比例 → 提前终局
    pub mercy_ratio: f32,
    /// 慈悲检查间隔（每 N 手查一次，省 area_count 开销）
    pub mercy_interval: u32,
}

impl Default for PlayoutOpts {
    fn default() -> Self {
        PlayoutOpts { max_moves: 0, mercy_ratio: 0.35, mercy_interval: 24 }
    }
}

/// 从当前局面模拟到终局。board 会被修改（调用方传克隆）。
pub fn playout(board: &mut Board, to_move: Color, ko: Option<u16>, rng: &mut Rng, opts: &PlayoutOpts) -> PlayoutResult {
    let n = board.points() as u32;
    let max_moves = if opts.max_moves == 0 { n * 3 } else { opts.max_moves };
    let mercy = ((n as f32) * opts.mercy_ratio) as i32;
    let mut to_move = to_move;
    let mut ko = ko;
    let mut passes = 0u8;
    let mut played: u32 = 0;

    // 候选缓冲 + 着法记录 + 局部性
    let mut cand: Vec<u16> = Vec::with_capacity(board.points());
    let mut log: Vec<(u16, Color)> = Vec::with_capacity(256);
    let mut last: Option<u16> = None;
    let n_coord = board.size() as usize;

    while played < max_moves {
        if passes >= 2 { break; }
        cand.clear();
        for p in board.empties() {
            if board.quick_legal(p, to_move, ko) && !board.is_true_eye(p, to_move) {
                cand.push(p);
            }
        }
        if cand.is_empty() {
            // 无处可下（或只剩真眼）→ pass
            passes += 1;
            ko = None;
            log.push((PASS, to_move));
            last = None;
            to_move = to_move.opposite();
            played += 1;
            continue;
        }
        // 战术偏好（Pachi 式）：90% 概率优先提子/逃打吃
        // 无战术着时：50% 局部应答（距对方上一手切比雪夫距离 ≤2），否则全局均匀
        let global = || cand[rng.below(cand.len() as u32) as usize];
        let mv = if rng.unit() < 0.90 {
            tactical_move(board, to_move, ko, rng).unwrap_or_else(|| pick_local_or_global(&cand, last, n_coord, rng))
        } else {
            pick_local_or_global(&cand, last, n_coord, rng)
        };
        let info = board.play(mv, to_move);
        log.push((mv, to_move));
        last = Some(mv);
        ko = info.simple_ko;
        passes = 0;
        to_move = to_move.opposite();
        played += 1;

        // 慈悲规则：间隔检查面积差
        if opts.mercy_interval > 0 && played % opts.mercy_interval == 0 {
            let (b, w) = board.area_count();
            if (b - w).abs() >= mercy {
                capture_sweep(board, &mut to_move, &mut ko, &mut played, max_moves, rng);
                let (b, w) = board.area_count();
                let final_stones = board.stone_snapshot();
                return PlayoutResult { raw_score: b - w, final_stones, moves_played: played, move_log: log };
            }
        }
    }

    // 终局提净扫描（实战提净原则）：双方只走"能提对方一串"的着法，
    // 直到连续两次无提可走。死棋由此从盘面消失，area 计分自然正确。
    capture_sweep(board, &mut to_move, &mut ko, &mut played, max_moves, rng);

    let (b, w) = board.area_count();
    let final_stones = board.stone_snapshot();
    PlayoutResult { raw_score: b - w, final_stones, moves_played: played, move_log: log }
}

/// 局部性：50% 在距上一手 ≤2 的候选里选（围棋"应答在局部"的强先验），否则全局
#[inline]
fn pick_local_or_global(cand: &[u16], last: Option<u16>, n: usize, rng: &mut Rng) -> u16 {
    if let Some(lp) = last {
        if lp != PASS && rng.unit() < 0.5 {
            let lx = lp as usize % n;
            let ly = lp as usize / n;
            let local: Vec<u16> = cand.iter().copied()
                .filter(|&p| {
                    let dx = (p as usize % n) as i32 - lx as i32;
                    let dy = (p as usize / n) as i32 - ly as i32;
                    dx.abs() <= 2 && dy.abs() <= 2
                })
                .collect();
            if !local.is_empty() {
                return local[rng.below(local.len() as u32) as usize];
            }
        }
    }
    cand[rng.below(cand.len() as u32) as usize]
}

/// 四邻坐标（越界为 None）
#[inline]
fn neighbors(x: usize, y: usize, n: usize) -> [(usize, usize); 4] {
    let mut r = [(usize::MAX, usize::MAX); 4];
    if y > 0 { r[0] = (x, y - 1); }
    if y + 1 < n { r[1] = (x, y + 1); }
    if x > 0 { r[2] = (x - 1, y); }
    if x + 1 < n { r[3] = (x + 1, y); }
    r
}

/// 战术着法：优先提对方被打吃的串；其次延伸救自己被打吃的串
/// （延伸点需带来 ≥2 口气：自空邻点 + 可连接的 ≥2 气友串）。
fn tactical_move(board: &Board, mover: Color, ko: Option<u16>, rng: &mut Rng) -> Option<u16> {
    let n = board.size() as usize;
    let mut caps: Vec<u16> = Vec::new();
    let mut saves: Vec<u16> = Vec::new();
    for p in board.empties() {
        let x = p as usize % n;
        let y = p as usize / n;
        let mut is_cap = false;
        let mut is_save = false;
        let mut own_lib_gain = 0u32;
        for (qx, qy) in neighbors(x, y, n) {
            if qx == usize::MAX { continue; }
            let qi = (qy * n + qx) as u16;
            let c = board.color_at(qi);
            if c == Color::Empty {
                own_lib_gain += 1; // 延伸点的自空邻点
            } else if c == mover {
                let libs = board.chain_libs(qi);
                if libs == 1 { is_save = true; }
                else if libs >= 2 { own_lib_gain += 2; } // 接上 ≥2 气友串
            } else if board.chain_libs(qi) == 1 {
                is_cap = true;
            }
        }
        if is_cap { caps.push(p); }
        else if is_save && own_lib_gain >= 2 && board.quick_legal(p, mover, ko) {
            saves.push(p);
        }
    }
    if !caps.is_empty() {
        let idx = rng.below(caps.len() as u32) as usize;
        if board.quick_legal(caps[idx], mover, ko) { return Some(caps[idx]); }
        for &c in &caps {
            if board.quick_legal(c, mover, ko) { return Some(c); }
        }
    }
    if !saves.is_empty() {
        let idx = rng.below(saves.len() as u32) as usize;
        return Some(saves[idx]);
    }
    None
}

/// 找一个能提对方棋串的落点（mover 视角）：空点 p 若是某敌方 1 气串的最后一气。
fn find_capture(board: &Board, mover: Color) -> Option<u16> {
    for p in board.empties() {
        // 用坐标重算四邻（Board 未公开邻接枚举）
        let n = board.size() as usize;
        let x = p as usize % n;
        let y = p as usize / n;
        let mut probe = |q: Option<(usize, usize)>| -> bool {
            match q {
                Some((qx, qy)) => {
                    let qi = (qy * n + qx) as u16;
                    let c = board.color_at(qi);
                    if c != Color::Empty && c != mover && board.chain_libs(qi) == 1 {
                        // 填 p 是否就是提那口气？p 必须是那串的气——
                        // 简化：只要邻串 1 气且 p 为空即 p 是其气（p 相邻于该串）
                        true
                    } else { false }
                }
                None => false,
            }
        };
        if probe(if y == 0 { None } else { Some((x, y - 1)) })
            || probe(if y + 1 == n { None } else { Some((x, y + 1)) })
            || probe(if x == 0 { None } else { Some((x - 1, y)) })
            || probe(if x + 1 == n { None } else { Some((x + 1, y)) }) {
            return Some(p);
        }
    }
    None
}

/// 提净扫描主循环
fn capture_sweep(board: &mut Board, to_move: &mut Color, ko: &mut Option<u16>, played: &mut u32, max_moves: u32, rng: &mut Rng) {
    let mut passes = 0u8;
    while *played < max_moves {
        if passes >= 2 { break; }
        match find_capture(board, *to_move) {
            Some(mv) if board.quick_legal(mv, *to_move, *ko) => {
                let info = board.play(mv, *to_move);
                *ko = info.simple_ko;
                passes = 0;
            }
            _ => {
                passes += 1;
                *ko = None;
            }
        }
        *to_move = to_move.opposite();
        *played += 1;
        let _ = rng;
    }
}

/// 便捷：在克隆盘上模拟（不动原局面）
pub fn playout_on_clone(board: &Board, to_move: Color, ko: Option<u16>, rng: &mut Rng, opts: &PlayoutOpts) -> PlayoutResult {
    let mut b = board.clone();
    playout(&mut b, to_move, ko, rng, opts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::rules::Rules;
    use crate::engine::game::Game;

    #[test]
    fn playout_terminates_and_scores() {
        let mut rng = Rng::new(42);
        for seed in 0..20u64 {
            let g = Game::new(Rules::chinese(9));
            let r = playout_on_clone(&g.board, g.to_move, None, &mut Rng::new(seed * 31 + 7), &PlayoutOpts::default());
            assert!(r.moves_played > 0);
            // 9路随机对局面积差应有界
            assert!(r.raw_score.abs() <= 81, "seed={seed} raw={}", r.raw_score);
        }
        let _ = rng;
    }

    #[test]
    fn playout_deterministic_and_sane() {
        // 同种子必须产生完全一致的结果（可复现性）
        let g = Game::new(Rules::chinese(9));
        let r1 = playout_on_clone(&g.board, g.to_move, None, &mut Rng::new(777), &PlayoutOpts::default());
        let r2 = playout_on_clone(&g.board, g.to_move, None, &mut Rng::new(777), &PlayoutOpts::default());
        assert_eq!(r1.raw_score, r2.raw_score);
        assert_eq!(r1.moves_played, r2.moves_played);
        // 实测随机对局 9 路黑先胜率约 52.5%（先手优势存在但被随机性稀释）；
        // 400 样本下 3σ 置信区间约 ±7.5%，取 45% 为下界防止回归
        let mut black_wins = 0;
        let games = 400;
        for i in 0..games {
            let g = Game::new(Rules::chinese(9));
            let r = playout_on_clone(&g.board, g.to_move, None, &mut Rng::new(1000 + i as u64 * 31), &PlayoutOpts::default());
            if r.winner(0.0) == Color::Black { black_wins += 1; }
        }
        assert!(black_wins * 100 / games >= 45, "黑胜率异常偏低: {black_wins}/{games}");
    }

    #[test]
    fn mercy_rule_early_exit() {
        // 黑先摆一大片，模拟应快速因慈悲规则结束
        let g = Game::new(Rules::chinese(9));
        let mut b = g.board.clone();
        // 黑占三行
        let mut moves = 0;
        for y in 6..9 {
            for x in 0..9 {
                if b.color_at((y * 9 + x) as u16) == Color::Empty {
                    b.play((y * 9 + x) as u16, Color::Black);
                    moves += 1;
                }
            }
        }
        let r = playout_on_clone(&b, Color::White, None, &mut Rng::new(1), &PlayoutOpts::default());
        assert!(r.raw_score > 0);
        assert!(r.moves_played < 81, "慈悲规则应提前结束: {}", r.moves_played);
    }
}
