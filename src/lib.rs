//! 超级AI围棋大战 —— 引擎库
//!
//! 模块总览见 docs/RULES_ANALYSIS.md：每条围棋规则都映射到具体模块与测试。
pub mod engine;

pub use engine::board::{Board, Color, MoveInfo, MAX_P, PASS};
pub use engine::game::{Game, IllegalMove};
pub use engine::rules::{KoRule, Rules, ScoringSystem};
