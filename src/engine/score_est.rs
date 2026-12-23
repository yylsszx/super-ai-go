//! 死棋判定与形势估计：蒙特卡洛 ownership 统计（RULES_ANALYSIS §9.5）。
//!
//! 从当前局面跑 N 个 playout，统计每个点最终成为黑/白的频率：
//! - 盘上活子若平均归属倾向对方（频率 < 阈值）→ 判死子；
//! - 空点归属概率 → 形势热力图（UI 展示）。
//! 人工改判优先级最高（scoring::final_score 的 dead_marks 由 UI 合成）。

use crate::engine::board::{Board, Color, MAX_P};
use crate::engine::game::Game;
use crate::engine::playout::{playout_on_clone, PlayoutOpts};
use crate::engine::rng::Rng;

#[derive(Clone, Debug)]
pub struct OwnershipEstimate {
    /// 每点黑方归属频率 [0,1]（盘外/无效点为 -1）
    pub black_owner: [f32; MAX_P],
    /// 自动判定的死子点位
    pub dead_stones: Vec<u16>,
    pub playouts: u32,
    /// 黑方目差估计（含贴目，黑视角，未归一化）
    pub score_mean: f32,
    /// 黑方模拟胜率 [0,1]（N 个 playout 中黑胜比例——认输/形势展示用）
    pub black_winrate: f32,
}

/// 从 game 当前局面估计（不动局面）。
pub fn estimate(game: &Game, playouts: u32, seed: u64) -> OwnershipEstimate {
    estimate_board(&game.board, game.to_move, game.rules.komi, playouts, seed)
}

pub fn estimate_board(board: &Board, to_move: Color, komi: f32, playouts: u32, seed: u64) -> OwnershipEstimate {
    let n = board.points();
    let mut black_cnt = [0u32; MAX_P];
    let mut empty_cnt = [0u32; MAX_P];
    let mut score_sum = 0f32;
    let mut black_wins = 0u32;
    let opts = PlayoutOpts::default();
    for i in 0..playouts {
        let mut rng = Rng::new(seed.wrapping_mul(0x9E37_79B9).wrapping_add((i as u64).wrapping_mul(0x2545_F491_4F6C_DD1D)));
        let r = playout_on_clone(board, to_move, None, &mut rng, &opts);
        score_sum += r.score_with_komi(komi);
        if r.winner(komi) == Color::Black { black_wins += 1; }
        for p in 0..n {
            if r.final_stones[p] == 1 { black_cnt[p] += 1; }
            else if r.final_stones[p] == 0 { empty_cnt[p] += 1; }
        }
    }
    let mut black_owner = [-1.0f32; MAX_P];
    for p in 0..n {
        black_owner[p] = black_cnt[p] as f32 / playouts as f32;
    }
    // 死子判定：盘上棋子在模拟终局中"不再是自己颜色"（被提净或易主）的
    // 频率 ≥ 0.65 → 判死。被提后留空也是死（实战提净原则）。
    let mut dead_stones = Vec::new();
    for p in 0..n {
        let pt = p as u16;
        match board.color_at(pt) {
            Color::Black => {
                // 丢失 = 留空 或 易主为白 = N - 黑出现次数
                let lost = playouts - black_cnt[p];
                if lost as f32 / playouts as f32 >= 0.65 { dead_stones.push(pt); }
            }
            Color::White => {
                // 丢失 = 留空 或 易主为黑 = N - 白出现次数
                let lost = playouts - (playouts - black_cnt[p] - empty_cnt[p]);
                if lost as f32 / playouts as f32 >= 0.65 { dead_stones.push(pt); }
            }
            Color::Empty => {}
        }
    }
    OwnershipEstimate {
        black_owner,
        dead_stones,
        playouts,
        score_mean: score_sum / playouts as f32,
        black_winrate: black_wins as f32 / playouts as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::game::Game;
    use crate::engine::rules::Rules;
    use crate::engine::scoring::final_score;

    fn q(size: u8, s: &str) -> u16 { Board::parse_coord(size, s).unwrap() }

    /// 白角部串（D9 D8 E8 F8 F9 E7）只含一只真眼 E9、被黑墙完全封死 → 死棋。
    fn build_dead_white_group(g: &mut Game) {
        let seq = ["C9", "D9", "C8", "D8", "D7", "E8", "E6", "F8", "F7", "F9", "G8", "E7", "G9"];
        for s in seq { g.play(q(9, s)).unwrap_or_else(|e| panic!("{s}: {e:?}")); }
        // 白串仅剩真眼 E9 一口气
        assert_eq!(g.board.chain_libs(q(9, "E8")), 1);
    }

    #[test]
    fn dead_group_detected() {
        let mut g = Game::new(Rules::chinese(9));
        build_dead_white_group(&mut g);
        let est = estimate(&g, 50, 7);
        let dead: Vec<String> = est.dead_stones.iter().map(|&p| g.board.coord(p)).collect();
        // 白 6 子串应（至少大部分）被判死
        assert!(
            est.dead_stones.contains(&q(9, "E8")) && est.dead_stones.contains(&q(9, "D9")),
            "白死串应被判定: {dead:?}"
        );
        let s_alive = final_score(&g, &[]);
        let s_dead = final_score(&g, &est.dead_stones);
        assert!(s_dead.margin > s_alive.margin, "{:?} > {:?}", s_dead.margin, s_alive.margin);
    }

    #[test]
    fn alive_two_eye_group_not_marked() {
        // 黑 13 子块含 B2/D2 两只真眼 → 任何模拟下都活
        let seq = ["A1", "E9", "B1", "E8", "C1", "E7", "D1", "E6", "E1", "F9",
                   "A2", "F8", "C2", "F7", "E2", "F6", "A3", "G9", "B3", "G8",
                   "C3", "G7", "D3", "G6", "E3"];
        let mut g = Game::new(Rules::chinese(9));
        for s in seq { g.play(q(9, s)).unwrap_or_else(|e| panic!("{s}: {e:?}")); }
        // 两只真眼确认
        assert!(g.board.is_true_eye(q(9, "B2"), crate::engine::board::Color::Black));
        assert!(g.board.is_true_eye(q(9, "D2"), crate::engine::board::Color::Black));
        let est = estimate(&g, 50, 11);
        let dead: Vec<String> = est.dead_stones.iter().map(|&p| g.board.coord(p)).collect();
        assert!(!est.dead_stones.contains(&q(9, "A1")), "两眼活块 A1 不应判死: {dead:?}");
    }
}
