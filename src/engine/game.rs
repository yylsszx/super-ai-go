//! 对局状态机：合法性总检（占据/自杀/简单劫/超劫）、虚手、认输、悔棋、历史管理。
//! 规则依据 docs/RULES_ANALYSIS.md §4-§6、§11。

use crate::engine::board::{Board, Color, MoveInfo, PASS};
use crate::engine::rules::{handicap_points, KoRule, Rules};
use std::collections::HashSet;

/// 情景超劫用：轮走方位哈希（白方轮走时 XOR）
const SIDE_HASH: u64 = 0x2B99_2D_DDA7_1A3_C5;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IllegalMove {
    GameOver,
    Occupied,
    Suicide,
    Ko,
    Superko,
    NotEmpty,
}

impl IllegalMove {
    pub fn describe(&self) -> &'static str {
        match self {
            IllegalMove::GameOver => "对局已结束",
            IllegalMove::Occupied => "该点已有棋子",
            IllegalMove::Suicide => "自杀着法（本规则下禁止）",
            IllegalMove::Ko => "打劫：须先寻劫材",
            IllegalMove::Superko => "全局同形再现（超劫禁着）",
            IllegalMove::NotEmpty => "非法输入",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Phase {
    Playing,
    /// 连续两次虚手，棋盘静止，待计分（死子判定后）
    Scoring,
    /// 认输
    Resigned(Color),
    /// 计分完成
    Finished,
}

#[derive(Clone)]
struct Snapshot {
    board: Board,
    to_move: Color,
    simple_ko: Option<u16>,
    pass_count: u8,
    n_pos_hashes: usize,
    n_situ_hashes: usize,
    n_hashes: usize,
    n_moves: usize,
}

pub struct Game {
    pub rules: Rules,
    pub board: Board,
    pub to_move: Color,
    pub moves: Vec<u16>,
    pub infos: Vec<MoveInfo>,
    /// 每手之后的局面哈希（含初始空局面）
    hashes: Vec<u64>,
    /// 位置超劫集合
    pos_hashes: HashSet<u64>,
    /// 情景超劫集合（哈希^轮走方）
    situ_hashes: HashSet<u64>,
    /// 当前轮走方禁止立即回提的简单劫点
    simple_ko: Option<u16>,
    pass_count: u8,
    pub phase: Phase,
    undo_stack: Vec<Snapshot>,
}

impl Game {
    pub fn new(rules: Rules) -> Game {
        let board = Board::new(rules.size);
        let mut g = Game {
            rules: rules.clone(),
            board,
            to_move: Color::Black,
            moves: Vec::with_capacity(512),
            infos: Vec::with_capacity(512),
            hashes: vec![0u64], // 空局面哈希占位，play 后写入真实值
            pos_hashes: HashSet::new(),
            situ_hashes: HashSet::new(),
            simple_ko: None,
            pass_count: 0,
            phase: Phase::Playing,
            undo_stack: Vec::new(),
        };
        // 让子摆位：黑方摆 n 子后白先行
        if g.rules.handicap > 0 {
            for &p in &handicap_points(g.rules.size, g.rules.handicap) {
                // 摆位不可能是自杀/劫，直接落
                let _ = g.board.play(p, Color::Black);
            }
            g.to_move = Color::White;
        }
        let h = g.board.hash();
        g.hashes[0] = h;
        g.pos_hashes.insert(h);
        g.situ_hashes.insert(h ^ if g.to_move == Color::White { SIDE_HASH } else { 0 });
        g
    }

    #[inline]
    pub fn phase(&self) -> Phase { self.phase }
    #[inline]
    pub fn is_over(&self) -> bool {
        !matches!(self.phase, Phase::Playing)
    }
    #[inline]
    pub fn move_count(&self) -> usize { self.moves.len() }

    /// 合法性详检（不改动局面）。规则全部在此汇集（RULES_ANALYSIS §4）。
    pub fn check_legal(&self, mv: u16) -> Result<(), IllegalMove> {
        if self.is_over() { return Err(IllegalMove::GameOver); }
        if mv == PASS { return Ok(()); }
        if !self.board.is_empty(mv) { return Err(IllegalMove::Occupied); }
        // 自杀：中日规则非法；TT 合法（棋串即刻消失）
        if !self.rules.allow_suicide && self.board.is_suicide(mv, self.to_move) {
            return Err(IllegalMove::Suicide);
        }
        match self.rules.ko_rule {
            KoRule::Simple => {
                if self.simple_ko == Some(mv) { return Err(IllegalMove::Ko); }
            }
            KoRule::PositionalSuperko | KoRule::SituationalSuperko => {
                // 简单劫是超劫的子集，但独立判可给出更准确的原因
                if self.simple_ko == Some(mv) { return Err(IllegalMove::Ko); }
                // 模拟落子取最终局面哈希（含提子）——RULES_ANALYSIS §5.4
                let mut b2 = self.board.clone();
                let _info = b2.play(mv, self.to_move);
                let h = b2.hash();
                match self.rules.ko_rule {
                    KoRule::PositionalSuperko => {
                        if self.pos_hashes.contains(&h) { return Err(IllegalMove::Superko); }
                    }
                    _ => {
                        let nxt = self.to_move.opposite();
                        let key = h ^ if nxt == Color::White { SIDE_HASH } else { 0 };
                        if self.situ_hashes.contains(&key) { return Err(IllegalMove::Superko); }
                    }
                }
            }
        }
        Ok(())
    }

    /// 是否合法（快速布尔版）
    pub fn is_legal(&self, mv: u16) -> bool {
        self.check_legal(mv).is_ok()
    }

    /// 落子 / 虚手。成功返回本手信息。
    pub fn play(&mut self, mv: u16) -> Result<MoveInfo, IllegalMove> {
        self.check_legal(mv)?;
        self.push_snapshot();
        if mv == PASS {
            self.pass_count += 1;
            self.simple_ko = None;
            self.infos.push(MoveInfo::default());
            self.moves.push(PASS);
            self.push_hash();
            if self.pass_count >= 2 {
                self.phase = Phase::Scoring;
            }
            self.to_move = self.to_move.opposite();
            return Ok(MoveInfo::default());
        }
        let info = self.board.play(mv, self.to_move);
        self.pass_count = 0;
        self.simple_ko = info.simple_ko;
        self.infos.push(info);
        self.moves.push(mv);
        self.push_hash();
        self.to_move = self.to_move.opposite();
        Ok(info)
    }

    fn push_hash(&mut self) {
        // 注意：本函数在 play() 中于轮走方切换【之前】调用，
        // 故情景超劫 key 必须用"下一手方" = to_move.opposite()。
        let h = self.board.hash();
        self.hashes.push(h);
        self.pos_hashes.insert(h);
        let next = self.to_move.opposite();
        let key = h ^ if next == Color::White { SIDE_HASH } else { 0 };
        self.situ_hashes.insert(key);
    }

    /// 认输：winner = 对方
    pub fn resign(&mut self, loser: Color) {
        self.phase = Phase::Resigned(loser.opposite());
    }

    /// 悔棋（研究/人机模式）
    pub fn undo(&mut self) -> bool {
        let Some(s) = self.undo_stack.pop() else { return false; };
        self.board = s.board;
        self.to_move = s.to_move;
        self.simple_ko = s.simple_ko;
        self.pass_count = s.pass_count;
        self.moves.truncate(s.n_moves);
        self.infos.truncate(s.n_moves);
        self.hashes.truncate(s.n_hashes);
        // 哈希集合只收缩到当前长度对应的历史（重建集合内容）
        self.pos_hashes.clear();
        self.situ_hashes.clear();
        for &h in &self.hashes {
            self.pos_hashes.insert(h);
            // situ 键需对应当时轮走方——快照里没存每步轮走方，但可由 parity 推：
            // hashes[i] 对应第 i 手后的局面，轮走方 = (i 偶 → White? no: 初始黑走)。
        }
        // 简单可靠方案：situ 集合按 hashes 顺序与轮走方交替重建
        let mut side = if self.rules.handicap > 0 { Color::White } else { Color::Black };
        for i in 0..self.hashes.len() {
            let key = self.hashes[i] ^ if side == Color::White { SIDE_HASH } else { 0 };
            self.situ_hashes.insert(key);
            side = side.opposite();
            let _ = i;
        }
        self.phase = Phase::Playing;
        true
    }

    fn push_snapshot(&mut self) {
        self.undo_stack.push(Snapshot {
            board: self.board.clone(),
            to_move: self.to_move,
            simple_ko: self.simple_ko,
            pass_count: self.pass_count,
            n_pos_hashes: self.pos_hashes.len(),
            n_situ_hashes: self.situ_hashes.len(),
            n_hashes: self.hashes.len(),
            n_moves: self.moves.len(),
        });
    }

    /// 当前所有合法着法（含 PASS；自动对弈用）
    pub fn legal_moves(&self) -> Vec<u16> {
        let mut v = Vec::new();
        if !self.is_over() {
            for p in self.board.empties() {
                if self.check_legal(p).is_ok() { v.push(p); }
            }
            v.push(PASS);
        }
        v
    }

    /// 上一手坐标（SGF/复盘用）
    pub fn last_move(&self) -> Option<u16> {
        self.moves.last().copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::board::Board;

    fn g19() -> Game { Game::new(Rules::chinese(19)) }
    fn p(s: &str) -> u16 { Board::parse_coord(19, s).unwrap() }

    #[test]
    fn basic_play_and_turn_order() {
        let mut g = g19();
        assert_eq!(g.to_move, Color::Black);
        g.play(p("Q16")).unwrap();
        assert_eq!(g.to_move, Color::White);
        g.play(p("D4")).unwrap();
        assert_eq!(g.to_move, Color::Black);
        assert_eq!(g.moves.len(), 2);
    }

    #[test]
    fn occupied_rejected() {
        let mut g = g19();
        g.play(p("K10")).unwrap();
        assert_eq!(g.play(p("K10")), Err(IllegalMove::Occupied));
    }

    #[test]
    fn suicide_rejected_cn() {
        // 自杀形：黑 B1 仅剩 A1 一口气（白 A2/C1/B2 围困）。
        // 黑 A1 落子后成 {A1,B1} 串 0 气、无提子 → 自杀。
        let seq = ["B1", "A2", "Q16", "C1", "Q4", "B2"];
        let mut g = g19();
        for s in seq { g.play(p(s)).unwrap(); }
        assert_eq!(g.board.chain_libs(p("B1")), 1);
        // 中国规则：自杀非法
        assert_eq!(g.play(p("A1")), Err(IllegalMove::Suicide));
        // Tromp-Taylor：自杀合法，整串 {A1,B1} 立即消失、白方得 2 子。
        // （注：纯单子自杀因复现上一局面会被位置超劫拦截——那是超劫的正确行为；
        //   此形两子俱亡，局面改变，故合法。）
        let mut t = Game::new(Rules::tromp_taylor(19));
        for s in seq { t.play(p(s)).unwrap(); }
        assert!(t.play(p("A1")).is_ok());
        assert!(t.board.is_empty(p("A1")) && t.board.is_empty(p("B1")));
        assert_eq!(t.board.captured_by(Color::White), 2);
    }

    /// 标准单劫形（board.rs simple_ko_point_detected 同款）：
    /// 黑 E5 孤子被白 E6/E4/F5 包围仅剩 D5 一气，D5 其余邻点 C5/D4/D6 为黑。
    /// 白 D5 提 E5 后，黑立即回提 E5 违反简单劫/超劫。
    fn setup_single_ko(g: &mut Game) {
        for s in ["E5", "E6", "D6", "E4", "D4", "F5", "C5"] { g.play(p(s)).unwrap(); }
        // 7 手后轮白，白 D5 提劫
        g.play(p("D5")).unwrap();
        assert!(g.board.is_empty(p("E5")));
    }

    #[test]
    fn ko_immediate_recapture_forbidden() {
        let mut g = g19();
        setup_single_ko(&mut g);
        assert_eq!(g.play(p("E5")), Err(IllegalMove::Ko));
        // 黑寻劫（Q16），白应劫（D16）后，黑可回提
        g.play(p("Q16")).unwrap();
        g.play(p("D16")).unwrap();
        let info = g.play(p("E5")).unwrap();
        assert_eq!(info.captured, 1);
    }

    /// 三劫循环（围棋规则分水岭案例，RULES_ANALYSIS §5.4）：
    /// 三个互不影响的单劫，各方轮番提取。简单劫（日本规则）无法阻止循环；
    /// 位置超劫（中国规则）在第 7 手提取时检出全局同形再现。
    fn build_triple_ko(ko_rule: KoRule) -> Game {
        let mut rules = Rules::chinese(19);
        rules.ko_rule = ko_rule;
        let mut g = Game::new(rules);
        // 劫单元1（黑子为猎物）：B: E5 C5 D4 D6 / W: E6 E4 F5，劫点 D5
        // 劫单元2（白子为猎物）：W: E15 D16 D14 C15 / B: E16 E14 F15，劫点 D15
        // 劫单元3（黑子为猎物）：B: Q15 P16 P14 O15 / W: Q16 Q14 R15，劫点 P15
        let build = [
            ("E5", Color::Black), ("E6", Color::White), ("D6", Color::Black), ("E4", Color::White),
            ("D4", Color::Black), ("F5", Color::White), ("C5", Color::Black),
            ("E15", Color::White), ("E16", Color::Black), ("D16", Color::White), ("E14", Color::Black),
            ("D14", Color::White), ("F15", Color::Black), ("C15", Color::White),
            ("Q15", Color::Black), ("Q16", Color::White), ("P16", Color::Black), ("Q14", Color::White),
            ("P14", Color::Black), ("R15", Color::White), ("O15", Color::Black),
        ];
        for (s, _c) in build { g.play(p(s)).expect(s); }
        assert_eq!(g.to_move, Color::White); // 21 手后轮白
        g
    }

    #[test]
    fn triple_ko_japanese_simple_ko_cycles_forever() {
        let mut g = build_triple_ko(KoRule::Simple);
        // 白提劫1 → 黑提劫2 → 白提劫3 → 黑回提1 → 白回提2 → 黑回提3（同形再现）
        // 日本规则（简单劫）：全部合法；再循环一轮也合法。
        for round in 0..2 {
            for s in ["D5", "D15", "P15", "E5", "E15", "Q15"] {
                g.play(p(s)).unwrap_or_else(|e| panic!("round {round} {s}: {e:?}"));
            }
        }
        // 循环还在继续（日本规则下三劫循环无解，实战判无胜负/重赛——引擎如实放行）
        assert!(g.play(p("D5")).is_ok());
    }

    #[test]
    fn triple_ko_positional_superko_bans_repetition() {
        let mut g = build_triple_ko(KoRule::PositionalSuperko);
        for s in ["D5", "D15", "P15", "E5", "E15"] {
            g.play(p(s)).unwrap_or_else(|e| panic!("{s}: {e:?}"));
        }
        // 第 6 手回提后全局同形再现 → 中国规则禁着
        assert_eq!(g.play(p("Q15")), Err(IllegalMove::Superko));
    }

    #[test]
    fn triple_ko_situational_superko_also_bans() {
        // 同形再现时轮走方相同（白）→ 情景超劫同样禁止
        let mut g = build_triple_ko(KoRule::SituationalSuperko);
        for s in ["D5", "D15", "P15", "E5", "E15"] {
            g.play(p(s)).unwrap();
        }
        assert_eq!(g.play(p("Q15")), Err(IllegalMove::Superko));
    }

    #[test]
    fn pass_pass_ends_scoring_phase() {
        let mut g = g19();
        g.play(p("Q16")).unwrap();
        g.play(PASS).unwrap();
        assert_eq!(g.phase(), Phase::Playing);
        g.play(PASS).unwrap();
        assert_eq!(g.phase(), Phase::Scoring);
        assert_eq!(g.play(p("D4")), Err(IllegalMove::GameOver));
    }

    #[test]
    fn resign_flow() {
        let mut g = g19();
        g.play(p("Q16")).unwrap();
        g.resign(Color::White);
        assert_eq!(g.phase(), Phase::Resigned(Color::Black));
        assert!(g.is_over());
    }

    #[test]
    fn undo_restores_state() {
        let mut g = g19();
        g.play(p("Q16")).unwrap();
        g.play(p("D4")).unwrap();
        let hash_before = g.board.hash();
        g.play(p("Q4")).unwrap();
        assert_ne!(g.board.hash(), hash_before);
        assert!(g.undo());
        assert_eq!(g.board.hash(), hash_before);
        assert_eq!(g.to_move, Color::Black);
        assert!(g.play(p("Q4")).is_ok());
        assert_eq!(g.moves.len(), 3);
        // 连续悔棋
        assert!(g.undo());
        assert!(g.undo());
        assert_eq!(g.moves.len(), 1);
    }

    #[test]
    fn handicap_game_white_moves_first() {
        let mut rules = Rules::chinese(19);
        rules.handicap = 4;
        let g = Game::new(rules);
        assert_eq!(g.to_move, Color::White);
        for s in ["Q16", "D4", "Q4", "D16"] {
            assert!(g.board.color_at(p(s)) == Color::Black, "{s} 应为黑");
        }
        assert!(g.board.color_at(p("K10")) == Color::Empty);
    }

    #[test]
    fn snapback_is_legal() {
        // 角部倒扑（交替落子）：白 A2、白 B1 各剩 A1 一口气；
        // 黑 A1 落点四邻全白但可双提 → 必须合法（"先提后判"顺序）。
        let mut rules = Rules::japanese(9);
        rules.ko_rule = KoRule::Simple;
        let mut g = Game::new(rules);
        let q = |s: &str| Board::parse_coord(9, s).unwrap();
        g.play(q("A3")).unwrap();
        g.play(q("A2")).unwrap();
        g.play(q("B2")).unwrap();
        g.play(q("B1")).unwrap();
        g.play(q("C1")).unwrap();
        g.play(q("E5")).unwrap();
        assert_eq!(g.board.chain_libs(q("A2")), 1);
        assert_eq!(g.board.chain_libs(q("B1")), 1);
        assert!(g.is_legal(q("A1")));
        let info = g.play(q("A1")).unwrap();
        assert_eq!(info.captured, 2);
        assert!(g.board.is_empty(q("A2")) && g.board.is_empty(q("B1")));
    }

    #[test]
    fn tsumego_snapback_full_shape() {
        // 完整倒扑死活形（9×9 角部，逐点验证过）：
        //   白 B2-C2-C3 串仅剩 C4 一口气；C4 其余邻点 B4/D4/C5 均为白。
        //   黑 C4 送吃点四邻全白——若无提子规则即自杀；先提后判 → 合法提 3 子。
        //   5 . . . . . .   行5(y=4)：白 C5
        //   4 . W . W . .   行4(y=5)：白 B4 D4，空 C4(倒扑点)
        //   3 . X . X . .   行3(y=6)：黑 B3 D3
        //   2 . W W . X .   行2(y=7)：白 B2 C2，黑 D2
        //   1 . X X . . .   行1(y=8)：黑 B1 C1
        //   列 A B C D E
        let mut rules = Rules::chinese(9);
        rules.ko_rule = KoRule::PositionalSuperko;
        let mut g = Game::new(rules);
        let q = |s: &str| Board::parse_coord(9, s).unwrap();
        // 交替 12 手摆形：黑 A2 B1 C1 D2 B3 D3 / 白 B2 C2 C3 B4 D4 C5
        for (mv, _) in [
            ("A2", 0), ("B2", 1), ("B1", 0), ("C2", 1), ("C1", 0), ("C3", 1),
            ("D2", 0), ("B4", 1), ("B3", 0), ("D4", 1), ("D3", 0), ("C5", 1),
        ] {
            g.play(q(mv)).unwrap_or_else(|e| panic!("{mv}: {e:?}"));
        }
        // 白 B2-C2-C3 串仅剩 C4 一口气
        assert_eq!(g.board.chain_libs(q("C3")), 1);
        // 黑 C4 倒扑：四邻全白但提 3 子 → 合法
        assert!(g.is_legal(q("C4")));
        let info = g.play(q("C4")).unwrap();
        assert_eq!(info.captured, 3);
        assert!(g.board.is_empty(q("B2")) && g.board.is_empty(q("C2")) && g.board.is_empty(q("C3")));
        // 黑 C4 提子后孤子，唯一邻空点是 C3（B4/D4/C5 均为白）——这正是倒扑：
        // 白可回提 C4 一子，但黑再 C3 送入将提回更多。规则测试核心（先提后判）已完成。
        assert_eq!(g.board.chain_libs(q("C4")), 1);
        g.board.check_integrity().unwrap();
    }

}