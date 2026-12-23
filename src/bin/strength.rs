//! strength：强度对照测试。
//! 用法：go-strength --net web/model9-distilled.bin --games 6
//! 蒸馏网络(MCTS) vs naive 与 vs 纯MCTS(同访问数) 的胜率。
use go_engine::engine::board::{Board, Color, PASS};
use go_engine::engine::game::Game;
use go_engine::engine::mcts::{Mcts, MctsOpts, NoPolicy};
use go_engine::engine::naive::NaivePlayer;
use go_engine::engine::nn::NeuralNet;
use go_engine::engine::rng::Rng;
use go_engine::engine::rules::Rules;
use go_engine::engine::score_est::estimate;
use go_engine::engine::scoring::final_score;
use std::time::Instant;

struct NeuralHolder<'a> { net: &'a mut NeuralNet }
impl<'a> go_engine::engine::mcts::PolicySource for NeuralHolder<'a> {
    fn evaluate(&mut self, b: &Board, t: Color, k: Option<u16>)
        -> Option<go_engine::engine::mcts::PolicyValue> {
        Some(self.net.eval_position(b, t, k))
    }
}

fn play_game(net: &mut NeuralNet, net_black: bool, visits: u32, vs_rules: bool, seed: u64) -> Option<Color> {
    let mut g = Game::new(Rules::chinese(9));
    let mut naive = NaivePlayer::new(seed.wrapping_add(31));
    let mut rng = Rng::new(seed);
    let mut net_mcts: Option<Mcts> = None;
    let mut steps = 0;
    while !g.is_over() && steps < 150 {
        let is_net_turn = (g.to_move == Color::Black) == net_black;
        let mv = if is_net_turn {
            let ko = g.infos.last().and_then(|i| i.simple_ko);
            let need_new = match &net_mcts {
                Some(t) => { let (b, c, _) = t.position(); b.hash() != g.board.hash() || c != g.to_move }
                None => true,
            };
            if need_new {
                let opts = MctsOpts { max_visits: visits, max_time_ms: 120_000, komi: 7.5, ..MctsOpts::default() };
                net_mcts = Some(Mcts::new(g.board.clone(), g.to_move, ko, opts, seed));
            }
            let t = net_mcts.as_mut().unwrap();
            let mut h = NeuralHolder { net };
            t.search(&mut h, u32::MAX);
            let (mv, _, _) = t.best_move();
            mv
        } else if vs_rules {
            let ko = g.infos.last().and_then(|i| i.simple_ko);
            let opts = MctsOpts { max_visits: visits, max_time_ms: 120_000, komi: 7.5, ..MctsOpts::default() };
            let mut m = Mcts::new(g.board.clone(), g.to_move, ko, opts, seed + steps as u64);
            let mut nop = NoPolicy;
            m.search(&mut nop, visits);
            m.best_move().0
        } else {
            naive.genmove(&g)
        };
        let mv = if g.check_legal(mv).is_ok() { mv } else { PASS };
        g.play(mv).unwrap();
        steps += 1;
        if let Some(t) = &mut net_mcts {
            let ko = g.infos.last().and_then(|i| i.simple_ko);
            t.advance(mv, &g.board, g.to_move, ko);
        }
    }
    if g.is_over() {
        if let go_engine::engine::game::Phase::Resigned(w) = g.phase() { return Some(w); }
    }
    let est = estimate(&g, 40, 5);
    final_score(&g, &est.dead_stones).winner
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |f: &str, d: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i+1)).cloned().unwrap_or(d.to_string());
    let net_path = get("--net", "web/model9-distilled.bin");
    let games: u32 = get("--games", "6").parse().unwrap();
    let visits: u32 = get("--visits", "600").parse().unwrap();

    let data = std::fs::read(&net_path).expect("读网络权重");
    let mut net = NeuralNet::load_bytes(&data).expect("解析网络");
    println!("网络：{}", net.save_prelude());

    // 1) 蒸馏网络 vs naive（黑白各半）—— 可用 --skip-naive 跳过以省时
    if std::env::args().any(|a| a == "--skip-naive") {
        println!("（跳过 vs naive 段）");
    } else {
        let t0 = Instant::now();
        let mut wins = 0; let mut total = 0;
        for i in 0..games {
            for &nb in &[true, false] {
                if let Some(w) = play_game(&mut net, nb, visits, false, 1000 + i as u64 * 13) {
                    total += 1;
                    if (w == Color::Black) == nb { wins += 1; }
                }
            }
        }
        println!("蒸馏网络(×{visits}) vs naive：{wins}/{total} 胜（{:.0}s）", t0.elapsed().as_secs());
    }

    // 2) 蒸馏网络 vs 同访问数纯规则MCTS（先验价值验证）
    let mut wins2 = 0; let mut total2 = 0;
    for i in 0..games {
        for &nb in &[true, false] {
            if let Some(w) = play_game(&mut net, nb, visits, true, 5000 + i as u64 * 17) {
                total2 += 1;
                if (w == Color::Black) == nb { wins2 += 1; }
            }
        }
    }
    println!("蒸馏网络(×{visits}) vs 纯规则MCTS(×{visits})：{wins2}/{total2} 胜");
    let _ = PASS;
}
