//! Naive AI：初学者风格的启发式棋手。
//! 作为"LLM 棋手"的默认实现（不接真实 LLM 时的本地人格），也用于给 MCTS 当陪练。

use crate::engine::board::{Board, Color, PASS};
use crate::engine::game::Game;
use crate::engine::rng::Rng;

#[derive(Clone)]
pub struct NaivePlayer {
    pub name: String,
    rng: Rng,
    /// 走子时附带的人类风格解说
    pub last_comment: String,
    /// 最近一次建议的着法（LLM 回退等外部取用）
    pub last_move: u16,
}

impl NaivePlayer {
    pub fn new(seed: u64) -> NaivePlayer {
        NaivePlayer {
            name: "Naive AI".into(),
            rng: Rng::new(seed),
            last_comment: String::new(),
            last_move: PASS,
        }
    }

    pub fn set_name(&mut self, name: &str) {
        self.name = name.to_string();
    }

    /// 生成一步棋 + 人格化解说
    pub fn genmove(&mut self, game: &Game) -> u16 {
        let board = &game.board;
        let me = game.to_move;
        let opp = me.opposite();
        let n = board.size() as usize;
        let mut best: Vec<u16> = Vec::new();
        let mut best_score = i32::MIN;
        let mut comment = String::new();

        for p in board.empties() {
            if !game.is_legal(p) {
                continue;
            }
            let (score, tag) = self.eval_move(board, p, me, opp, n, game);
            if score > best_score {
                best_score = score;
                best.clear();
                best.push(p);
                comment = tag;
            } else if score == best_score {
                best.push(p);
            }
        }

        if best.is_empty() {
            self.last_comment = "没有合适的地方了，虚手。".into();
            self.last_move = PASS;
            return PASS;
        }
        let idx = self.rng.below(best.len() as u32) as usize;
        let mv = best[idx];
        self.last_comment = format!("{}（{}）", board.coord(mv), comment);
        self.last_move = mv;
        mv
    }

    fn eval_move(&mut self, board: &Board, p: u16, me: Color, opp: Color, n: usize, game: &Game) -> (i32, String) {
        let x = p as usize % n;
        let y = p as usize / n;
        let nbrs = [
            if y > 0 { Some((x, y - 1)) } else { None },
            if y + 1 < n { Some((x, y + 1)) } else { None },
            if x > 0 { Some((x - 1, y)) } else { None },
            if x + 1 < n { Some((x + 1, y)) } else { None },
        ];
        let at = |q: Option<(usize, usize)>| -> Option<u16> {
            q.map(|(qx, qy)| (qy * n + qx) as u16)
        };

        let mut score = 0i32;
        let mut tag = String::new();

        // 1) 模拟提子数（在克隆上落子测 captured）
        let mut sim = board.clone();
        let info = sim.play(p, me);
        if info.captured > 0 {
            score += 100 + info.captured as i32 * 30;
            tag = format!("吃掉 {} 子！", info.captured);
            // 提完自己别剩一口气（送吃）
            let libs = sim.chain_libs(p);
            if libs == 1 { score -= 60; tag += "（不过自己只剩一口气了）"; }
        }

        // 2) 救自己的打吃串（延伸后气 ≥2）
        for q in nbrs.iter().filter_map(|&q| at(q)) {
            if board.color_at(q) == me && board.chain_libs(q) == 1 {
                let libs_after = sim.chain_libs(p);
                if libs_after >= 2 {
                    score += 80;
                    if tag.is_empty() { tag = "长气逃出打吃".into(); }
                } else if libs_after == 1 && info.captured == 0 {
                    score -= 40; // 逃完还是一口气，呆呆的
                }
            }
        }

        // 3) 别自杀送吃（中国规则下 is_legal 已挡自杀；这里罚"送吃"）
        let my_libs = sim.chain_libs(p);
        if my_libs == 1 && info.captured == 0 {
            score -= 100;
            if tag.is_empty() { tag = "……这里落子会被吃".into(); }
        }

        // 4) 打吃对方（落子后对方某邻串变 1 气）
        for q in nbrs.iter().filter_map(|&q| at(q)) {
            if board.color_at(q) == opp {
                let before = board.chain_libs(q);
                if before >= 2 {
                    // 找该串在模拟盘上的对应子
                    let stones_same = sim.color_at(q) == opp;
                    if stones_same && sim.chain_libs(q) == 1 {
                        score += 30;
                        if tag.is_empty() { tag = "打吃！".into(); }
                    }
                }
            }
        }

        // 5) 开局占角（3-3 到 4-4 位）与边
        let edge_dist = x.min(n - 1 - x).min(y.min(n - 1 - y)) as i32;
        let move_num = game.moves.len() as i32;
        if move_num < 12 {
            match edge_dist {
                2 | 3 => { score += 25; if tag.is_empty() { tag = "占个大场".into(); } } // 4线附近
                1 => { score += 5; }
                0 => { score -= 30; if tag.is_empty() { tag = "一线不急着下".into(); } }
                _ => { score += 10; if tag.is_empty() { tag = "先取外势".into(); } }
            }
        } else {
            // 中盘：适度靠近对方棋子（接触战）与自己阵形连接
            let mut near_opp = false;
            let mut near_own = false;
            for q in nbrs.iter().filter_map(|&q| at(q)) {
                match board.color_at(q) {
                    c if c == opp => near_opp = true,
                    c if c == me => near_own = true,
                    _ => {}
                }
            }
            if near_opp { score += 12; }
            if near_own { score += 6; }
            if edge_dist == 0 { score -= 40; }
        }

        // 6) 少量随机偏好（避免每局完全一样）
        score += self.rng.below(8) as i32;
        if tag.is_empty() { tag = "感觉这里不错".into(); }
        (score, tag)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::rules::Rules;

    #[test]
    fn naive_beats_random() {
        // naive（启发式）vs 纯随机，执黑执白各 2 局，naive 应全胜
        use crate::engine::game::Game;
        for (naive_black, seed) in [(true, 11u64), (true, 12), (false, 13), (false, 14)] {
            let mut g = Game::new(Rules::chinese(9));
            let mut naive = NaivePlayer::new(seed);
            let mut rng = Rng::new(seed * 31);
            let mut steps = 0;
            while !g.is_over() && steps < 300 {
                let is_naive = (g.to_move == Color::Black) == naive_black;
                let mv = if is_naive {
                    naive.genmove(&g)
                } else {
                    let legal = g.legal_moves();
                    legal[rng.below(legal.len() as u32) as usize]
                };
                g.play(mv).unwrap();
                steps += 1;
            }
            let s = crate::engine::scoring::final_score(&g, &[]);
            let naive_color = if naive_black { Color::Black } else { Color::White };
            assert_eq!(s.winner, Some(naive_color),
                "naive({}执) 应获胜: {}", if naive_black { "黑" } else { "白" }, s.describe());
        }
    }

    #[test]
    fn naive_takes_corner_opening() {
        let mut g = Game::new(Rules::chinese(9));
        let mut naive = NaivePlayer::new(99);
        let mut first_moves = Vec::new();
        for _ in 0..4 {
            let mv = naive.genmove(&g);
            g.play(mv).unwrap();
            first_moves.push(g.board.coord(mv));
        }
        // 前几手应落在 3 线/中部（非一线）
        for c in &first_moves {
            let row: usize = c.chars().last().unwrap().to_digit(10).unwrap() as usize;
            assert!(row >= 3 && row <= 7, "开局不应下一线: {c} ({:?})", first_moves);
        }
    }
}
