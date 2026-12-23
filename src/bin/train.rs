//! go-train：激进自学习神经网络训练（AlphaZero 流程）。
//!
//! 自对弈（当前网络引导的 MCTS + Dirichlet 噪声 + 温度采样）
//!   → 训练样本（特征、访问分布、终局胜负）
//!   → 训练（策略交叉熵 + 价值 MSE，Adam）
//!   → 循环，定期保存权重。
//!
//! 示例：
//!   cargo run --release --bin go-train -- --games 16 --visits 200 --out web/model9.bin
//!
//! 强度说明（诚实声明）：职业大师水平需要数十万盘 + GPU 集群（AlphaZero 用了
//! 1000+ TPU）。本程序交付的是**完整、正确的训练管线**；沙箱内的演示轮次
//! 产出一个真实学到了围棋规律的网络（见 README 实测），继续加轮次可线性提升。

use go_engine::engine::board::{Color, PASS};
use go_engine::engine::game::Game;
use go_engine::engine::mcts::{Mcts, MctsOpts};
use go_engine::engine::nn::{encode_features, NeuralNet, N_PLANES};
use go_engine::engine::rules::Rules;
use go_engine::engine::scoring::final_score;
use go_engine::engine::score_est::estimate;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |flag: &str, default: &str| -> String {
        args.iter().position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .cloned()
            .unwrap_or_else(|| default.to_string())
    };
    let games: usize = get("--games", "16").parse().unwrap();
    let visits: u32 = get("--visits", "200").parse().unwrap();
    let size: usize = get("--size", "9").parse().unwrap();
    let out_path = get("--out", "web/model9.bin");
    let save_every: usize = get("--save-every", "4").parse().unwrap();
    let temp_plies: usize = get("--temp-plies", "12").parse().unwrap();

    println!("══════ 自学习神经网络训练（AlphaZero 流程）══════");
    println!("棋盘 {size}×{size} · 自对弈 {games} 局 · 每手 MCTS {visits} 访问");
    let mut net = NeuralNet::small(size);
    println!("网络：{}", net.save_prelude());

    struct Sample {
        feat: Vec<f32>,
        policy: Vec<f32>,
        value: f32, // 黑视角 ±1
    }
    let mut samples: Vec<Sample> = Vec::new();
    let mut rng_seed = 0x1234u64;
    let t0 = Instant::now();

    for gno in 1..=games {
        let game_start = Instant::now();
        let mut game = Game::new(Rules::chinese(size as u8));
        let mut mcts: Option<Mcts> = None;
        let mut game_samples: Vec<Sample> = Vec::new();

        loop {
            if game.is_over() || game.moves.len() > 160 { break; }
            let ko = game.infos.last().and_then(|i| i.simple_ko);
            // 网络引导的 MCTS（训练模式：Dirichlet 噪声）
            let opts = MctsOpts {
                max_visits: visits,
                max_time_ms: 60_000,
                komi: 7.5,
                dirichlet_alpha: 0.3,
                dirichlet_weight: 0.25,
                ..MctsOpts::default()
            };
            let _ = &opts;
            let m = match &mut mcts {
                Some(m) if matches!(m.position(), (b, c, _) if b.hash() == game.board.hash() && c == game.to_move) => m,
                _ => {
                    mcts = Some(Mcts::new(game.board.clone(), game.to_move, ko, opts.clone(), rng_seed));
                    rng_seed += 0x9E37;
                    mcts.as_mut().unwrap()
                }
            };
            // 逐手重建搜索树（每手 visits 少，重建可接受），网络实例借用不克隆
            let mut holder = NeuralPolicyHolder { net: &mut net };
            let mut m2 = Mcts::new(game.board.clone(), game.to_move, ko, opts.clone(), rng_seed);
            m2.search(&mut holder, visits);
            rng_seed += 0x1234;

            // 记录训练样本：特征 + 访问分布
            let dist = m2.root_distribution();
            if !dist.is_empty() {
                let mut feat = vec![0.0f32; N_PLANES * size * size];
                encode_features(&game.board, game.to_move, ko, &mut feat);
                let mut policy_t = vec![0.0f32; size * size + 1];
                let total_v: u32 = dist.iter().map(|&(_, v)| v).sum();
                for &(mv, v) in &dist {
                    let idx = if mv == PASS { size * size } else { mv as usize };
                    if idx < policy_t.len() {
                        policy_t[idx] = v as f32 / total_v as f32;
                    }
                }
                game_samples.push(Sample { feat, policy: policy_t, value: 0.0 });
            }

            // 选着：前 temp_plies 手温度采样（探索），之后贪心
            let mv = if game.moves.len() < temp_plies {
                m2.sampled_move(1.0)
            } else {
                m2.best_move().0
            };
            let mv = if game.check_legal(mv).is_ok() { mv } else {
                let legal = game.legal_moves();
                if legal.is_empty() { PASS } else { legal[0] }
            };
            game.play(mv).unwrap();
            let ko2 = game.infos.last().and_then(|i| i.simple_ko);
            m2.advance(mv, &game.board, game.to_move, ko2);
            mcts = Some(m2);
        }

        // 终局结果（黑视角 ±1）
        let z_black = if game.is_over() {
            match game.phase() {
                go_engine::engine::game::Phase::Resigned(w) => {
                    if w == Color::Black { 1.0 } else { -1.0 }
                }
                _ => {
                    let est = estimate(&game, 40, 999);
                    let s = final_score(&game, &est.dead_stones);
                    if s.winner == Some(Color::Black) { 1.0 } else if s.winner == Some(Color::White) { -1.0 } else { 0.0 }
                }
            }
        } else {
            0.0
        };
        for s in &mut game_samples { s.value = z_black; }
        let n_s = game_samples.len();
        samples.extend(game_samples);

        // 训练：本局样本 × 2 轮
        net.set_train_mode(true);
        let mut loss_sum = 0.0f32;
        let mut loss_n = 0usize;
        for _epoch in 0..2 {
            // 简单洗牌（确定性）
            let mut order: Vec<usize> = (0..samples.len()).collect();
            let mut r = go_engine::engine::rng::Rng::new(rng_seed + _epoch as u64);
            for i in (1..order.len()).rev() {
                let j = r.below((i + 1) as u32) as usize;
                order.swap(i, j);
            }
            for &si in order.iter().take(samples.len()) {
                let s = &samples[si];
                // 注意借用：train_step 需要 &mut net，样本先克隆出小向量
                let feat = s.feat.clone();
                let pol = s.policy.clone();
                let v = s.value;
                let l = net.train_step(&feat, &pol, v, 2e-3);
                loss_sum += l;
                loss_n += 1;
            }
        }
        net.set_train_mode(false);

        if gno % save_every == 0 || gno == games {
            let _ = net.save(&out_path);
        }
        println!("第 {:>3} 局：{} 手 · 样本 {:>4} · 本局黑{} · 累计样本 {:>5} · 平均损失 {:.4} · 用时 {:.0}s（总 {:.0}s）",
            gno,
            game.moves.len(),
            n_s,
            if z_black > 0.0 { "胜" } else if z_black < 0.0 { "负" } else { "和" },
            samples.len(),
            loss_sum / loss_n.max(1) as f32,
            game_start.elapsed().as_secs(),
            t0.elapsed().as_secs());
    }

    let _ = net.save(&out_path);
    println!("══════ 完成：权重已保存到 {} ══════", out_path);
    println!("{}", net.save_prelude());
}

/// 桥接：让 MCTS 能借用外部网络（避免每手克隆网络）
struct NeuralPolicyHolder<'a> {
    net: &'a mut NeuralNet,
}

impl<'a> go_engine::engine::mcts::PolicySource for NeuralPolicyHolder<'a> {
    fn evaluate(&mut self, board: &go_engine::engine::board::Board,
                to_move: Color, ko: Option<u16>)
        -> Option<go_engine::engine::mcts::PolicyValue> {
        Some(self.net.eval_position(board, to_move, ko))
    }
}
