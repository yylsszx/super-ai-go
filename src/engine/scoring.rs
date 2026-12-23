//! 终局计分：中国数子法 / 日本数目法 / Tromp-Taylor。
//! 死子由外部（人工标记或 score_est 自动估计）传入，本模块只管精确计分。

use crate::engine::board::{Board, Color};
use crate::engine::game::Game;
use crate::engine::rules::ScoringSystem;

#[derive(Clone, Debug)]
pub struct ScoreResult {
    /// 黑方得分（数子=面积；数目=围空+提子）
    pub black: f32,
    /// 白方得分（含贴目）
    pub white: f32,
    pub komi: f32,
    /// None = 和棋（贴目整数值时可能）
    pub winner: Option<Color>,
    /// black - white（正=黑胜差，单位：目/点）
    pub margin: f32,
    pub detail: String,
}

impl ScoreResult {
    pub fn describe(&self) -> String {
        match self.winner {
            Some(Color::Black) => format!("黑胜 {}（黑 {} : 白 {}）", fmt_margin(self.margin), fmt_num(self.black), fmt_num(self.white)),
            Some(Color::White) => format!("白胜 {}（黑 {} : 白 {}）", fmt_margin(-self.margin), fmt_num(self.black), fmt_num(self.white)),
            _ => format!("和棋（黑 {} : 白 {}）", fmt_num(self.black), fmt_num(self.white)),
        }
    }
}

fn fmt_num(v: f32) -> String {
    if (v - v.round()).abs() < 1e-6 { format!("{}", v.round() as i64) } else { format!("{v:.1}") }
}
fn fmt_margin(v: f32) -> String {
    if (v - v.round()).abs() < 1e-6 { format!("{}目", v.round() as i64) } else { format!("{v:.1}目") }
}

/// 终局计分。`dead_marks`：人工/自动标记的死子点位。
/// - Area（中国）：删死子后 子+独占空；双活公共点自动为单官不计。
/// - Territory（日本）：删死子（计入对方提子）后 围空+提子；双活空点双方皆无目。
/// - TrompTaylor：不删死子，按盘面现状 子+独占空（实战提净原则）。
pub fn final_score(game: &Game, dead_marks: &[u16]) -> ScoreResult {
    let komi = game.rules.effective_komi();
    match game.rules.scoring {
        ScoringSystem::Area | ScoringSystem::Territory => {
            // 删除死子后的工作盘
            let mut b = game.board.clone();
            let mut dead_black = 0usize;
            let mut dead_white = 0usize;
            for &p in dead_marks {
                match b.color_at(p) {
                    Color::Black => { dead_black += 1; let _ = remove_stone(&mut b, p); }
                    Color::White => { dead_white += 1; let _ = remove_stone(&mut b, p); }
                    Color::Empty => {}
                }
            }
            match game.rules.scoring {
                ScoringSystem::Area => {
                    let (ba, wa) = b.area_count();
                    let black = ba as f32;
                    let white = wa as f32 + komi;
                    finish(black, white, komi, format!(
                        "中国规则·数子法：黑 {} 子地 · 白 {} 子地 + 贴目 {}（黑185胜基准）",
                        ba, wa, game.rules.komi))
                }
                _ => {
                    let (tb, tw) = b.territory_count();
                    // 提子：过程中被提 + 终局死子
                    let black_pris = game.board.captured_by(Color::Black) + dead_white as u32;
                    let white_pris = game.board.captured_by(Color::White) + dead_black as u32;
                    let black = tb as f32 + black_pris as f32;
                    let white = tw as f32 + white_pris as f32 + komi;
                    finish(black, white, komi, format!(
                        "日本规则·数目法：黑 {} 空 + {} 提 · 白 {} 空 + {} 提 + 贴目 {}",
                        tb, black_pris, tw, white_pris, game.rules.komi))
                }
            }
        }
        ScoringSystem::TrompTaylor => {
            let (ba, wa) = game.board.area_count();
            let black = ba as f32;
            let white = wa as f32 + komi;
            finish(black, white, komi, format!(
                "Tromp-Taylor：黑 {} · 白 {} + 贴目 {}（按盘面现状，不删死子）",
                ba, wa, game.rules.komi))
        }
    }
}

fn finish(black: f32, white: f32, komi: f32, detail: String) -> ScoreResult {
    let margin = black - white;
    let winner = if margin > 1e-6 {
        Some(Color::Black)
    } else if margin < -1e-6 {
        Some(Color::White)
    } else {
        None
    };
    ScoreResult { black, white, komi, winner, margin, detail }
}

/// 删除单个棋子（终局死子处理用，不做提子规则判断）。
/// 返回该子所属棋串是否因此整体"变弱"——此处不需要，恒返回 true。
fn remove_stone(b: &mut Board, p: u16) -> bool {
    if b.color_at(p) == Color::Empty { return false; }
    // 简单可靠方案：把该串整体读出，逐点清空（死子标记通常作用于整串）
    let mut stones = Vec::new();
    b.chain_stones(p, &mut stones);
    for &s in &stones {
        // 克隆盘计分专用：不维护气/哈希（final_score 保证不再对弈）
        b.debug_clear_stone(s);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::board::Board;
    use crate::engine::game::Game;
    use crate::engine::rules::Rules;

    fn q(size: u8, s: &str) -> u16 { Board::parse_coord(size, s).unwrap() }

    #[test]
    fn chinese_scoring_basic() {
        // 黑仅一子，白无子：全部空点只邻黑 → 黑 81 : 白 0 + 贴目 7.5
        let mut g = Game::new(Rules::chinese(9));
        g.play(q(9, "E5")).unwrap();
        g.play(crate::engine::board::PASS).unwrap();
        g.play(crate::engine::board::PASS).unwrap();
        let s = final_score(&g, &[]);
        assert_eq!(s.winner, Some(Color::Black));
        assert!((s.margin - 73.5).abs() < 1e-6);
        assert!(s.detail.contains("数子法"));
    }

    #[test]
    fn japanese_territory_basic() {
        // 9路：黑占一行（y=8），白占一行（y=0）→ 黑地 9+72空?不：黑 y=8 行，
        // 空区分两块？黑行把盘面分成上下？y=8 是底行，只有上方空区(72)只邻黑 → 黑空72。
        // 白占 y=0 顶行后，空区只邻……构造简单对称形：
        let mut g = Game::new(Rules::japanese(9));
        // 交替：黑底行、白顶行各 9 子 → 18 手
        for x in 0..9 {
            g.play((8 * 9 + x) as u16).unwrap(); // 黑
            if g.play((0 * 9 + x) as u16).is_err() { break; }
        }
        g.play(crate::engine::board::PASS).unwrap();
        g.play(crate::engine::board::PASS).unwrap();
        let s = final_score(&g, &[]);
        // 黑空 = 中间 63 点（只邻黑）？顶行白、底行黑，中间 7 行空区邻两色 → 无归属！
        // 黑空=白空=0；提子=0；黑 0 : 白 0 + 6.5 → 白胜 6.5
        assert_eq!(s.winner, Some(Color::White));
        assert!((s.margin + 6.5).abs() < 1e-6);
        assert!(s.detail.contains("数目法"));
    }

    #[test]
    fn dead_stone_removal_changes_result() {
        // 白角部一串被封死（单真眼）→ 判死后黑目差显著增大
        let mut g = Game::new(Rules::chinese(9));
        let seq = ["C9", "D9", "C8", "D8", "D7", "E8", "E6", "F8", "F7", "F9", "G8", "E7", "G9"];
        for s in seq { g.play(q(9, s)).unwrap(); }
        assert_eq!(g.board.chain_libs(q(9, "E8")), 1); // 白串仅剩眼位 E9
        let s_alive = final_score(&g, &[]);
        let s_dead = final_score(&g, &[q(9, "D9"), q(9, "D8"), q(9, "E8"), q(9, "F8"), q(9, "F9"), q(9, "E7")]);
        assert!(s_dead.margin > s_alive.margin + 10.0,
            "判死应大幅增加黑优势: {} > {}", s_dead.margin, s_alive.margin);
    }

    #[test]
    fn tromp_taylor_no_removal() {
        let mut g = Game::new(Rules::tromp_taylor(9));
        let seq = ["D4", "D5", "D6", "A1", "C5", "A9", "E5"];
        for s in seq { g.play(q(9, s)).unwrap(); }
        let s1 = final_score(&g, &[]);
        let s2 = final_score(&g, &[q(9, "D5")]); // TT 忽略死子标记
        assert_eq!(s1.margin, s2.margin);
        assert!(s1.detail.contains("Tromp-Taylor"));
    }

    #[test]
    fn phase_check() {
        use crate::engine::game::Phase;
        let mut g = Game::new(Rules::chinese(9));
        g.play(crate::engine::board::PASS).unwrap();
        g.play(crate::engine::board::PASS).unwrap();
        assert!(matches!(g.phase(), Phase::Scoring));
    }
}
