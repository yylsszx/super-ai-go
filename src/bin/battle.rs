//! go-battle：CLI 对战入口。
//! 示例：
//!   cargo run --release --bin go-battle -- --size 9 --black rules:800 --white llm:naive
//!   cargo run --release --bin go-battle -- --size 19 --black rules:6000 --white rules:6000 --rules chinese

use go_engine::engine::board::{Color, PASS};
use go_engine::engine::game::Game;
use go_engine::engine::players::{make_player, Battle, PlayerSpec};
use go_engine::engine::rules::Rules;
use std::time::Instant;

fn parse_player(tok: &str, default_visits: u32) -> PlayerSpec {
    // 格式 kind[:name 或 :visits]
    let mut it = tok.splitn(2, ':');
    let kind = it.next().unwrap_or("rules");
    let arg = it.next().unwrap_or("");
    let name = std::env::var("PLAYER_NAME").unwrap_or_default();
    let default_name = |k: &str| -> String {
        if name.is_empty() { format!("{k}棋手") } else { name.clone() }
    };
    match kind {
        "rules" => PlayerSpec::Rules {
            visits: arg.parse().unwrap_or(default_visits),
            time_ms: 60_000,
            name: default_name("本地规则"),
        },
        "neural" => PlayerSpec::Neural {
            visits: arg.parse().unwrap_or(default_visits),
            time_ms: 60_000,
            name: default_name("自学习网络"),
        },
        "katago" => PlayerSpec::KataGo {
            visits: arg.parse().unwrap_or(default_visits),
            time_ms: 120_000,
            name: default_name("KataGo人类模型"),
        },
        "llm" => PlayerSpec::Llm { name: default_name("LLM") },
        "random" => PlayerSpec::Random { name: default_name("随机") },
        "human" => PlayerSpec::Human { name: default_name("人类") },
        _ => PlayerSpec::Rules { visits: default_visits, time_ms: 60_000, name: default_name("本地规则") },
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |flag: &str, default: &str| -> String {
        args.iter().position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .cloned()
            .unwrap_or_else(|| default.to_string())
    };
    let size: u8 = get("--size", "9").parse().unwrap();
    let rules_name = get("--rules", "chinese");
    let seed: u64 = get("--seed", "42").parse().unwrap();
    let default_visits: u32 = get("--visits", "2000").parse().unwrap();
    let komi: f32 = get("--komi", "").parse().unwrap_or(if rules_name == "japanese" { 6.5 } else { 7.5 });
    let out_sgf = get("--out", "battle.sgf");
    let max_moves: usize = get("--max-moves", "600").parse().unwrap();

    let black_tok = get("--black", "rules");
    let white_tok = get("--white", "llm");

    let mut rules = Rules::preset_by_name(&rules_name, size);
    rules.komi = komi;

    let black_spec = parse_player(&black_tok, default_visits);
    let white_spec = parse_player(&white_tok, default_visits);

    println!("╔══════════════ 超级AI围棋大战 ══════════════");
    println!("║ 规则：{}", rules.describe());
    println!("║ 黑方：{}", black_spec.describe());
    println!("║ 白方：{}", white_spec.describe());
    println!("╚════════════════════════════════════════════");

    let game = Game::new(rules.clone());
    let black = make_player(black_spec, komi, seed);
    let white = make_player(white_spec, komi, seed.wrapping_add(9987));
    let mut battle = Battle::new(game, black, white);
    battle.max_moves = max_moves;
    battle.est_playouts = 24; // 每 16 步做形势估计用于认输判定
    battle.est_seed = seed;

    let start = Instant::now();
    let mut move_no = 0;
    loop {
        let mover = battle.game.to_move;
        match battle.step() {
            go_engine::engine::players::StepOutcome::Finished => break,
            go_engine::engine::players::StepOutcome::Played(mv) => {
                move_no += 1;
                let rec = battle.records.last().unwrap();
                let cap = if rec.captured > 0 { format!(" 提{}子!", rec.captured) } else { String::new() };
                let mark = match mover { Color::Black => "●", Color::White => "○", _ => "?" };
                println!(" {:>3} {} {:<4}{}  {}", move_no, mark, rec.coord, cap, rec.comment);
                let _ = mv;
            }
        }
    }
    let elapsed = start.elapsed().as_secs_f32();

    let result = battle.result();
    println!("────────────────────────────────────────────");
    println!("对局耗时 {:.1}s，共 {} 手", elapsed, move_no);
    println!("★ 结果：{}", result.winner_text);
    println!("棋谱（SGF）已保存：{out_sgf}");
    if std::env::var("GO_QUIET").is_err() {
        let _ = std::fs::write(&out_sgf, &result.sgf);
    } else {
        let _ = std::fs::write(&out_sgf, &result.sgf);
    }
    let _ = PASS;
}
