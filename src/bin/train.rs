//! go-train：神经网络训练（两种模式）。
//!
//! 模式一（默认）：激进自学习（AlphaZero 自对弈流程）
//!   cargo run --release --bin go-train -- --games 16 --visits 200 --out web/model9.bin
//!
//! 模式二（--distill）：大师蒸馏 —— 用 KataGo 强网络（如 kata1 b10c128，十亿步训练、
//!   超人类水平、全卷积支持 9 路）当教师：教师自我对弈生成局面，学生网络学习
//!   教师的政策分布与局面价值。监督信号比自对弈 RL 快一个数量级收敛。
//!   cargo run --release --bin go-train -- --distill --teacher /tmp/kata_b10c128.txt.gz \
//!     --games 40 --out web/model9-distilled.bin
//!
//! 强度说明（诚实）：学生网络容量有限（几十万参数、CPU 训练），蒸馏目标是
//!「尽快吸收大师级的开局/战术直觉」——配合 MCTS 搜索达到远超纯自对弈的水平。
//! 真正的"职业九段对局体验"由 KataGo 人类模型直载提供（Web UI 一键加载）。

use go_engine::engine::board::{Board, Color, PASS};
use go_engine::engine::game::Game;
use go_engine::engine::katago::{encode_katago_features, GameContext, KataGoModel};
use go_engine::engine::mcts::{Mcts, MctsOpts};
use go_engine::engine::nn::{encode_features, NeuralNet, N_PLANES};
use go_engine::engine::rules::Rules;
use go_engine::engine::scoring::final_score;
use go_engine::engine::score_est::estimate;
use std::time::Instant;

/// 训练样本：学生特征 + 政策目标（np+1 含 pass）+ 黑视角价值 [-1,1]
struct Sample {
    feat: Vec<f32>,
    policy: Vec<f32>,
    value_black: f32,
}

/// 学生训练（小批量 Adam，批 16）：单样本全步长更新会让策略头饱和坍缩
/// （实测 top1→100%）；批量累积梯度把更新噪声降低 √batch 倍，训练稳定。
fn train_student(net: &mut NeuralNet, samples: &[Sample], epochs: usize, lr: f32, seed: u64) -> f64 {
    const BATCH: usize = 16;
    let mut loss_sum = 0.0f64;
    let mut loss_n = 0usize;
    for epoch in 0..epochs {
        let mut order: Vec<usize> = (0..samples.len()).collect();
        let mut r = go_engine::engine::rng::Rng::new(seed.wrapping_add(epoch as u64 * 0x9E37));
        for i in (1..order.len()).rev() {
            let j = r.below((i + 1) as u32) as usize;
            order.swap(i, j);
        }
        for chunk in order.chunks(BATCH) {
            net.zero_grads();
            let mut batch_loss = 0.0f64;
            for &si in chunk {
                let s = &samples[si];
                batch_loss += net.forward_backward(&s.feat, &s.policy, s.value_black) as f64;
            }
            net.adam_apply(lr, 1.0 / chunk.len() as f32);
            loss_sum += batch_loss;
            loss_n += chunk.len();
        }
    }
    loss_sum / loss_n.max(1) as f64
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |flag: &str, default: &str| -> String {
        args.iter().position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .cloned()
            .unwrap_or_else(|| default.to_string())
    };
    if args.iter().any(|a| a == "--distill") {
        distill_main(&get);
    } else {
        selfplay_main(&get);
    }
}

// ================= 大师蒸馏 =================

fn distill_main(get: &dyn Fn(&str, &str) -> String) {
    let games: usize = get("--games", "40").parse().unwrap();
    let size: usize = get("--size", "9").parse().unwrap();
    let teacher_path = get("--teacher", "/tmp/kata_b10c128.txt.gz");
    let out_path = get("--out", "web/model9-distilled.bin");
    let epochs: usize = get("--epochs", "3").parse().unwrap();
    let lr: f32 = get("--lr", "8e-4").parse().unwrap();
    let seed0: u64 = get("--seed", "2023").parse().unwrap();

    println!("══════ 大师蒸馏训练（KataGo 教师 → SGNET 学生）══════");
    let t_load = Instant::now();
    let mut teacher = match KataGoModel::load_file(&teacher_path) {
        Ok(m) => m,
        Err(e) => { eprintln!("教师模型加载失败：{e}"); std::process::exit(1); }
    };
    println!("教师：{} v{} · 通道{} · 参数{:.1}M（加载 {:.1}s）",
        teacher.name, teacher.version, teacher.trunk_c, teacher.param_count() as f64 / 1e6,
        t_load.elapsed().as_secs_f32());
    let mut student = NeuralNet::standard(size);
    println!("学生：{}", student.save_prelude());

    let mut samples: Vec<Sample> = Vec::new();
    let t0 = Instant::now();
    let np = size * size;

    // 样本缓存：--data 文件存在则直接复用（重训不重生成）
    let data_path = get("--data", "");
    if !data_path.is_empty() && std::path::Path::new(&data_path).exists() {
        match load_samples(&data_path) {
            Ok(mut s) => {
                println!("复用缓存样本 {} 条（{}）", s.len(), data_path);
                samples.append(&mut s);
            }
            Err(e) => println!("缓存样本读取失败（忽略）：{e}"),
        }
    }

    for gno in 1..=games {
        let tg = Instant::now();
        let mut game = Game::new(Rules::chinese(size as u8));
        let mut ctx = GameContext::new(Rules::chinese(size as u8));
        let mut game_samples: Vec<Sample> = Vec::new();
        let mut rng = go_engine::engine::rng::Rng::new(seed0.wrapping_add(gno as u64 * 7919));

        loop {
            if game.is_over() || game.moves.len() > 90 { break; }
            let to_move = game.to_move;
            let ko = game.infos.last().and_then(|i| i.simple_ko);
            // ---- 教师评估 ----
            let feats = encode_katago_features(&ctx, to_move, ko, 0);
            let (logits, pla_win, _score) =
                teacher.raw_eval(&feats.spatial, &feats.global_feat, None, size);
            // 合法着法掩码 softmax → 教师政策目标
            let mut legal_mask = vec![false; np + 1];
            let mut max_l = f32::MIN;
            for p in 0..np as u16 {
                if game.board.color_at(p) == Color::Empty && game.check_legal(p).is_ok() {
                    legal_mask[p as usize] = true;
                    max_l = max_l.max(logits[p as usize]);
                }
            }
            legal_mask[np] = true; // pass 恒合法
            max_l = max_l.max(logits[np]);
            let mut probs = vec![0.0f32; np + 1];
            let mut sum = 0.0f32;
            for i in 0..np + 1 {
                if legal_mask[i] {
                    probs[i] = (logits[i] - max_l).exp();
                    sum += probs[i];
                }
            }
            for x in probs.iter_mut() { *x /= sum.max(1e-9); }

            // ---- 学生样本：学生特征 + 教师政策 + 教师价值 ----
            let mut feat = vec![0.0f32; N_PLANES * np];
            encode_features(&game.board, to_move, ko, &mut feat);
            let value_black = if to_move == Color::Black { pla_win } else { 1.0 - pla_win };
            game_samples.push(Sample {
                feat,
                policy: probs.clone(),
                value_black: value_black * 2.0 - 1.0,
            });

            // ---- 教师自我对弈：按政策温度采样（前 10 手 T=1.0，其后 0.5）----
            let temp = if game.moves.len() < 10 { 1.0f64 } else { 0.5 };
            let mut weights = Vec::with_capacity(np + 1);
            let mut total = 0.0f64;
            for &p in probs.iter() {
                let w = (p as f64).powf(1.0 / temp);
                weights.push(w);
                total += w;
            }
            let r = rng.next_f64() * total;
            let mut acc = 0.0;
            let mut mv = PASS;
            for (i, &w) in weights.iter().enumerate() {
                acc += w;
                if r <= acc { mv = if i == np { PASS } else { i as u16 }; break; }
            }
            if mv != PASS && game.check_legal(mv).is_err() { mv = PASS; }
            game.play(mv).unwrap();
            ctx.push(mv, game.board.clone());
        }

        // 终局日志
        let z = if game.is_over() {
            match game.phase() {
                go_engine::engine::game::Phase::Resigned(w) =>
                    if w == Color::Black { "黑中盘胜" } else { "白中盘胜" }.to_string(),
                _ => {
                    let est = estimate(&game, 30, 77);
                    final_score(&game, &est.dead_stones).describe()
                }
            }
        } else { "手数上限截断".to_string() };
        let n_s = game_samples.len();
        if !data_path.is_empty() {
            let _ = append_samples(&data_path, &game_samples);
        }
        samples.extend(game_samples);
        println!("第 {:>3} 局：{} 手 · {} · 样本 {:>3}（累计 {:>5}）· 生成 {:.0}s",
            gno, game.moves.len(), z, n_s, samples.len(), tg.elapsed().as_secs());

        // ---- 学生训练（每 10 局小步进 + 结束整训）----
        if gno % 10 == 0 {
            let l = train_student(&mut student, &samples, 1, lr, seed0 + gno as u64);
            let _ = student.save(&out_path);
            // 防坍缩诊断：空盘 top1 先验
            let b = Board::new(size as u8);
            let pv = student.eval_position(&b, Color::Black, None);
            let top1 = pv.priors.iter().map(|x| x.1).fold(0.0f32, f32::max);
            println!("  ↳ 学生小训 1 轮：损失 {:.4} · 空盘top1先验 {:.1}%{}（权重已存）",
                l, top1 * 100.0,
                if top1 > 0.95 { " ⚠️疑似坍缩" } else { "" });
        }
    }

    // ---- 总训练 ----
    let l = train_student(&mut student, &samples, epochs * 2, lr, seed0 + 999);
    let _ = student.save(&out_path);
    println!("══════ 完成：蒸馏权重 → {} ══════", out_path);
    println!("{} · 样本 {} · 总训损失 {:.4} · 总用时 {:.0}s",
        student.save_prelude(), samples.len(), l, t0.elapsed().as_secs());
}

// ---- 样本落盘（简单二进制：u32 条数 × 每条 [u32 feat_len, f32×feat, u32 pol_len, f32×pol, f32 value]）----
fn append_samples(path: &str, batch: &[Sample]) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    for s in batch {
        f.write_all(&(s.feat.len() as u32).to_le_bytes())?;
        for x in &s.feat { f.write_all(&x.to_le_bytes())?; }
        f.write_all(&(s.policy.len() as u32).to_le_bytes())?;
        for x in &s.policy { f.write_all(&x.to_le_bytes())?; }
        f.write_all(&s.value_black.to_le_bytes())?;
    }
    Ok(())
}

fn load_samples(path: &str) -> Result<Vec<Sample>, String> {
    let data = std::fs::read(path).map_err(|e| e.to_string())?;
    let mut off = 0usize;
    let mut out = Vec::new();
    let rd_u32 = |off: &mut usize| -> Result<u32, String> {
        if *off + 4 > data.len() { return Err("截断".into()); }
        let v = u32::from_le_bytes([data[*off], data[*off+1], data[*off+2], data[*off+3]]);
        *off += 4;
        Ok(v)
    };
    let rd_f32 = |off: &mut usize| -> Result<f32, String> {
        if *off + 4 > data.len() { return Err("截断".into()); }
        let v = f32::from_le_bytes([data[*off], data[*off+1], data[*off+2], data[*off+3]]);
        *off += 4;
        Ok(v)
    };
    while off < data.len() {
        let fl = rd_u32(&mut off)? as usize;
        let mut feat = Vec::with_capacity(fl);
        for _ in 0..fl { feat.push(rd_f32(&mut off)?); }
        let pl = rd_u32(&mut off)? as usize;
        let mut policy = Vec::with_capacity(pl);
        for _ in 0..pl { policy.push(rd_f32(&mut off)?); }
        let value = rd_f32(&mut off)?;
        out.push(Sample { feat, policy, value_black: value });
    }
    Ok(out)
}

// ================= AlphaZero 自对弈（原有模式）=================

fn selfplay_main(get: &dyn Fn(&str, &str) -> String) {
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

    let mut samples: Vec<Sample> = Vec::new();
    let mut rng_seed = 0x1234u64;
    let t0 = Instant::now();

    for gno in 1..=games {
        let game_start = Instant::now();
        let mut game = Game::new(Rules::chinese(size as u8));
        let mut game_samples: Vec<Sample> = Vec::new();

        loop {
            if game.is_over() || game.moves.len() > 160 { break; }
            let ko = game.infos.last().and_then(|i| i.simple_ko);
            let opts = MctsOpts {
                max_visits: visits,
                max_time_ms: 60_000,
                komi: 7.5,
                dirichlet_alpha: 0.3,
                dirichlet_weight: 0.25,
                ..MctsOpts::default()
            };
            // 逐手重建搜索树，网络实例借用不克隆
            let mut holder = NeuralPolicyHolder { net: &mut net };
            let mut m2 = Mcts::new(game.board.clone(), game.to_move, ko, opts.clone(), rng_seed);
            rng_seed += 0x1234;
            m2.search(&mut holder, visits);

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
                game_samples.push(Sample { feat, policy: policy_t, value_black: 0.0 });
            }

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
        }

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
        for s in &mut game_samples { s.value_black = z_black; }
        let n_s = game_samples.len();
        samples.extend(game_samples);

        let avg_loss = train_student(&mut net, &samples, 2, 2e-3, rng_seed);

        if gno % save_every == 0 || gno == games {
            let _ = net.save(&out_path);
        }
        println!("第 {:>3} 局：{} 手 · 样本 {:>4} · 本局黑{} · 累计样本 {:>5} · 平均损失 {:.4} · 用时 {:.0}s（总 {:.0}s）",
            gno,
            game.moves.len(),
            n_s,
            if z_black > 0.0 { "胜" } else if z_black < 0.0 { "负" } else { "和" },
            samples.len(),
            avg_loss,
            game_start.elapsed().as_secs(),
            t0.elapsed().as_secs());
    }

    let _ = net.save(&out_path);
    println!("══════ 完成：权重已保存到 {} ══════", out_path);
    println!("{}", net.save_prelude());
}

/// 桥接：让 MCTS 借用外部网络（避免每手克隆）
struct NeuralPolicyHolder<'a> {
    net: &'a mut NeuralNet,
}

impl<'a> go_engine::engine::mcts::PolicySource for NeuralPolicyHolder<'a> {
    fn evaluate(&mut self, board: &Board,
                to_move: Color, ko: Option<u16>)
        -> Option<go_engine::engine::mcts::PolicyValue> {
        Some(self.net.eval_position(board, to_move, ko))
    }
}
