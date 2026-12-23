//! 选手框架：统一的 Player trait + 对战驱动器。
//! 四类 AI：本地规则 MCTS / 自学习神经网络 / KataGo 人类模型 / LLM（默认 naive），
//! 另有 人类 / 随机 供研究。双方可任选组合对战。

use crate::engine::board::{Color, PASS};
use crate::engine::game::{Game, Phase};
use crate::engine::mcts::{Mcts, MctsOpts, NoPolicy, PolicySource};
use crate::engine::naive::NaivePlayer;
use crate::engine::rng::Rng;
use crate::engine::scoring::final_score;
use crate::engine::score_est::estimate;

/// 选手种类（配置可序列化，供 CLI / wasm / Web UI 共用）
#[derive(Clone, Debug)]
pub enum PlayerSpec {
    /// 本地规则引擎（极强）：纯 MCTS
    Rules { visits: u32, time_ms: u64, name: String },
    /// 激进自学习神经网络（AlphaZero 流程训练的自有网络）
    Neural { visits: u32, time_ms: u64, name: String },
    /// KataGo 人类棋风模型（.bin.gz 加载）
    KataGo { visits: u32, time_ms: u64, name: String },
    /// LLM 棋手（默认接入 naive AI）
    Llm { name: String },
    /// 人类（UI 点击落子；CLI 下用标准输入）
    Human { name: String },
    /// 纯随机（基线）
    Random { name: String },
}

impl PlayerSpec {
    pub fn describe(&self) -> String {
        match self {
            PlayerSpec::Rules { visits, name, .. } => format!("{name}（本地规则 MCTS ×{visits}）"),
            PlayerSpec::Neural { visits, name, .. } => format!("{name}（自学习神经网络 ×{visits}）"),
            PlayerSpec::KataGo { visits, name, .. } => format!("{name}（KataGo 人类模型 ×{visits}）"),
            PlayerSpec::Llm { name } => format!("{name}（LLM·naive 内核）"),
            PlayerSpec::Human { name } => format!("{name}（人类）"),
            PlayerSpec::Random { name } => format!("{name}（随机）"),
        }
    }
    pub fn name(&self) -> &str {
        match self {
            PlayerSpec::Rules { name, .. }
            | PlayerSpec::Neural { name, .. }
            | PlayerSpec::KataGo { name, .. }
            | PlayerSpec::Llm { name }
            | PlayerSpec::Human { name }
            | PlayerSpec::Random { name } => name,
        }
    }
}

/// 每步记录（复盘 / UI 展示）
#[derive(Clone, Debug)]
pub struct MoveRecord {
    pub color: Color,
    pub mv: u16,
    pub coord: String,
    pub captured: u16,
    pub comment: String,
    pub winrate_after: Option<f32>, // 走子方视角
}

#[derive(Clone, Debug)]
pub struct BattleResult {
    pub moves: Vec<MoveRecord>,
    pub winner_text: String,
    pub sgf: String,
}

pub trait Player {
    fn spec(&self) -> PlayerSpec;
    fn genmove(&mut self, game: &Game) -> u16;
    /// 本步解说（naive/LLM 人格；引擎类给胜率）
    fn comment(&self) -> String { String::new() }
    /// 通知：对局中任一方走了 mv（树同步等）
    fn on_move(&mut self, _mv: u16, _game: &Game) {}
}

// ---------------- MCTS 选手（本地规则引擎 / 神经网络 / KataGo 共用骨架）----------------

pub struct MctsPlayer {
    pub spec: PlayerSpec,
    opts: MctsOpts,
    tree: Option<Mcts>,
    seed: u64,
    last_wr: f32,
    pub policy: Box<dyn PolicySource>,
}

impl MctsPlayer {
    pub fn new(spec: PlayerSpec, komi: f32, seed: u64, policy: Box<dyn PolicySource>) -> MctsPlayer {
        let (visits, time_ms) = match &spec {
            PlayerSpec::Rules { visits, time_ms, .. }
            | PlayerSpec::Neural { visits, time_ms, .. }
            | PlayerSpec::KataGo { visits, time_ms, .. } => (*visits, *time_ms),
            _ => (2000, 5000),
        };
        let opts = MctsOpts {
            max_visits: visits.max(16),
            max_time_ms: time_ms.max(50),
            komi,
            ..MctsOpts::default()
        };
        MctsPlayer { spec, opts, tree: None, seed, last_wr: 0.5, policy }
    }
}

impl Player for MctsPlayer {
    fn spec(&self) -> PlayerSpec { self.spec.clone() }
    fn genmove(&mut self, game: &Game) -> u16 {
        // 局面变了没同步（防御性）：按局面重建
        let need_new = match &self.tree {
            Some(t) => {
                let (b, c, _) = t.position();
                b.hash() != game.board.hash() || c != game.to_move
            }
            None => true,
        };
        if need_new {
            let ko = game.infos.last().and_then(|i| i.simple_ko);
            self.tree = Some(Mcts::new(game.board.clone(), game.to_move, ko, self.opts.clone(), self.seed));
        }
        let tree = self.tree.as_mut().unwrap();
        tree.search(self.policy.as_mut(), u32::MAX);
        let (mv, wr, _pv) = tree.best_move();
        self.last_wr = wr;
        mv
    }
    fn comment(&self) -> String {
        format!("评估胜率 {:.1}%", self.last_wr * 100.0)
    }
    fn on_move(&mut self, mv: u16, game: &Game) {
        let ko = game.infos.last().and_then(|i| i.simple_ko);
        if let Some(t) = &mut self.tree {
            t.advance(mv, &game.board, game.to_move, ko);
        }
    }
}

// ---------------- Naive / Random ----------------

pub struct NaiveWrapper {
    pub spec: PlayerSpec,
    inner: NaivePlayer,
}

impl Player for NaiveWrapper {
    fn spec(&self) -> PlayerSpec { self.spec.clone() }
    fn genmove(&mut self, game: &Game) -> u16 { self.inner.genmove(game) }
    fn comment(&self) -> String { self.inner.last_comment.clone() }
}

pub struct RandomPlayer {
    pub spec: PlayerSpec,
    rng: Rng,
}

impl Player for RandomPlayer {
    fn spec(&self) -> PlayerSpec { self.spec.clone() }
    fn genmove(&mut self, game: &Game) -> u16 {
        let legal = game.legal_moves();
        legal[self.rng.below(legal.len() as u32) as usize]
    }
}

// ---------------- 对战驱动器 ----------------

pub struct Battle {
    pub game: Game,
    pub black: Box<dyn Player>,
    pub white: Box<dyn Player>,
    pub records: Vec<MoveRecord>,
    pub max_moves: usize,
    /// 每步后做形势估计的样本数（0 = 不估计，省时）
    pub est_playouts: u32,
    pub est_seed: u64,
    /// 双方连续 pass 终局；落后太多自动认输的阈值（胜率差距 0.995）
    pub resign_enabled: bool,
}

impl Battle {
    pub fn new(game: Game, black: Box<dyn Player>, white: Box<dyn Player>) -> Battle {
        Battle {
            game,
            black,
            white,
            records: Vec::new(),
            max_moves: 400,
            est_playouts: 0,
            est_seed: 7,
            resign_enabled: true,
        }
    }

    /// 走一步（由外部驱动：UI/CLI 逐步调用）
    pub fn step(&mut self) -> StepOutcome {
        if self.game.is_over() {
            return StepOutcome::Finished;
        }
        if self.game.moves.len() >= self.max_moves {
            return StepOutcome::Finished;
        }
        let mover = self.game.to_move;
        // 通知双方当前状态（树同步）
        let snapshot_game = clone_game(&self.game);
        self.black.on_move(last_move(&self.game), &snapshot_game);
        self.white.on_move(last_move(&self.game), &snapshot_game);

        let mv = match mover {
            Color::Black => self.black.genmove(&snapshot_game),
            Color::White => self.white.genmove(&snapshot_game),
            Color::Empty => unreachable!(),
        };
        // 合法性兜底：引擎给出的非法着（理论上不该发生）→ 随机找合法着
        let mv = if self.game.check_legal(mv).is_ok() {
            mv
        } else {
            let legal = self.game.legal_moves();
            if legal.is_empty() { PASS } else { legal[0] }
        };
        let info = self.game.play(mv).unwrap_or_default();
        let comment = match mover {
            Color::Black => self.black.comment(),
            Color::White => self.white.comment(),
            Color::Empty => unreachable!(),
        };
        let coord = if mv == PASS { "pass".to_string() } else { self.game.board.coord(mv) };
        let wr = if self.est_playouts > 0 && !self.game.is_over() {
            let est = estimate(&self.game, self.est_playouts, self.est_seed);
            Some(if mover == Color::Black { est.black_winrate } else { 1.0 - est.black_winrate })
        } else {
            None
        };
        self.records.push(MoveRecord {
            color: mover,
            mv,
            coord,
            captured: info.captured,
            comment,
            winrate_after: wr,
        });
        // 认输判定：全部模拟都认为败局已定才触发（保守）
        if self.resign_enabled && self.est_playouts >= 24 && self.game.moves.len() % 24 == 0 && !self.game.is_over() {
            let est = estimate(&self.game, self.est_playouts, self.est_seed);
            let loser = if est.black_winrate == 0.0 {
                Some(Color::Black)
            } else if est.black_winrate == 1.0 {
                Some(Color::White)
            } else {
                None
            };
            if let Some(l) = loser {
                self.game.resign(l);
                return StepOutcome::Finished;
            }
        }
        if self.game.is_over() { StepOutcome::Finished } else { StepOutcome::Played(mv) }
    }

    /// 跑完整局
    pub fn run(&mut self) -> BattleResult {
        loop {
            match self.step() {
                StepOutcome::Finished => break,
                StepOutcome::Played(_) => {}
            }
        }
        self.result()
    }

    pub fn result(&self) -> BattleResult {
        let winner_text = match self.game.phase() {
            Phase::Resigned(w) => {
                let (win_cn, lose_cn) = if w == Color::Black { ("黑", "白") } else { ("白", "黑") };
                format!("{win_cn}中盘胜（{lose_cn}认输）")
            }
            _ => {
                let est = estimate(&self.game, 60, self.est_seed);
                let s = final_score(&self.game, &est.dead_stones);
                let descr = s.describe();
                let extra = if !est.dead_stones.is_empty() {
                    format!("（自动判死子 {} 枚）", est.dead_stones.len())
                } else { String::new() };
                format!("{descr}{extra}")
            }
        };
        let sgf = crate::engine::sgf::game_to_sgf(
            &self.game,
            self.black.spec().name(),
            self.white.spec().name(),
            &winner_text,
        );
        BattleResult {
            moves: self.records.clone(),
            winner_text,
            sgf,
        }
    }
}

pub enum StepOutcome {
    Played(u16),
    Finished,
}

fn last_move(g: &Game) -> u16 {
    g.moves.last().copied().unwrap_or(PASS)
}

/// Game 不实现 Clone（含 HashSet），用重放构造副本
pub fn clone_game(g: &Game) -> Game {
    let mut ng = Game::new(g.rules.clone());
    // 直接重放 moves（让子摆位已含于 new；moves 从让子后开始记录 ✓）
    for &mv in &g.moves {
        let _ = ng.play(mv);
    }
    ng.phase = g.phase;
    ng
}

/// 按配置构造选手（native 侧；wasm 侧神经网络/KataGo 模型另行注入）
pub fn make_player(spec: PlayerSpec, komi: f32, seed: u64) -> Box<dyn Player> {
    let kind = spec_kind_id(&spec);
    match kind {
        0 | 1 | 2 => {
            // Rules / Neural / KataGo：MCTS 骨架（Neural/KataGo 无模型时退化为规则引擎，UI 提示加载）
            Box::new(MctsPlayer::new(spec, komi, seed, Box::new(NoPolicy)))
        }
        3 => {
            let name = spec.name().to_string();
            let mut n = NaiveWrapper { spec, inner: NaivePlayer::new(seed) };
            n.inner.set_name(&name);
            Box::new(n)
        }
        4 => Box::new(NaiveWrapper { spec, inner: NaivePlayer::new(seed) }),
        _ => Box::new(RandomPlayer { spec, rng: Rng::new(seed) }),
    }
}

fn spec_kind_id(spec: &PlayerSpec) -> u8 {
    match spec {
        PlayerSpec::Rules { .. } => 0,
        PlayerSpec::Neural { .. } => 1,
        PlayerSpec::KataGo { .. } => 2,
        PlayerSpec::Llm { .. } => 3,
        PlayerSpec::Human { .. } => 4,
        PlayerSpec::Random { .. } => 5,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::rules::Rules;

    #[test]
    fn battle_mcts_vs_naive() {
        // 极小访问数的 MCTS vs naive 跑通整局流程（结果不作强弱断言，只验证流程稳健）
        let game = Game::new(Rules::chinese(9));
        let black = make_player(
            PlayerSpec::Rules { visits: 50, time_ms: 500, name: "MCTS-小".into() }, 7.5, 1);
        let white = make_player(PlayerSpec::Llm { name: "Naive LLM".into() }, 7.5, 2);
        let mut battle = Battle::new(game, black, white);
        battle.est_playouts = 0; // 不做逐步估计（快）
        let result = battle.run();
        assert!(!result.winner_text.is_empty());
        assert!(result.sgf.starts_with("(;FF[4]"));
        assert!(!result.moves.is_empty());
        println!("MCTS(50) vs Naive: {}", result.winner_text);
    }
}
