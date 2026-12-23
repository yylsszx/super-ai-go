//! WASM 桥接层（零依赖，手写 ABI）：
//! - JSON in / JSON out（指针 + \0 结尾）
//! - 全局引擎实例（棋局 + 双方配置 + 模型）
//! - 分步思考 API（JS 每帧调用 step，保持 UI 响应）
//! - LLM 由 JS fetch 处理：llm_prompt() 出提示词与 naive 建议，结果经 play() 校验落子
//!
//! 编译：rustc --target wasm32-unknown-unknown -O --crate-type=cdylib

#![cfg(target_family = "wasm")]

use crate::engine::board::{Board, Color, MAX_P, PASS};
use crate::engine::game::{Game, Phase};
use crate::engine::katago::{encode_katago_features, encode_metadata, GameContext, KataGoModel, KataGoPolicy};
use crate::engine::mcts::{Mcts, MctsOpts, NoPolicy};
use crate::engine::naive::NaivePlayer;
use crate::engine::nn::NeuralNet;
use crate::engine::players::PlayerSpec;
use crate::engine::rules::{KoRule, Rules, ScoringSystem};
use crate::engine::score_est::estimate;
use crate::engine::scoring::final_score;
use crate::engine::sgf::game_to_sgf;

// ---------------- bump allocator（静态 arena，API 字符串专用；模型权重走 std 分配器）----------------

const HEAP_SIZE: usize = 32 * 1024 * 1024;
static mut HEAP: [u8; HEAP_SIZE] = [0; HEAP_SIZE];
static mut HEAP_POS: usize = 0;

#[no_mangle]
pub extern "C" fn heap_pos() -> usize {
    unsafe { HEAP_POS }
}

#[no_mangle]
pub unsafe extern "C" fn alloc(size: usize) -> *mut u8 {
    let pos = HEAP_POS;
    let aligned = (size + 7) & !7;
    if pos + aligned > HEAP_SIZE {
        // 环形复用：超限时重置（调用方已消费旧结果）
        HEAP_POS = aligned;
        return HEAP.as_mut_ptr();
    }
    HEAP_POS = pos + aligned;
    HEAP.as_mut_ptr().add(pos)
}

// ---------------- 引擎状态 ----------------

struct Engine {
    game: Game,
    black_spec: PlayerSpec,
    white_spec: PlayerSpec,
    visits: u32,
    neural: Option<NeuralNet>,
    katago: Option<KataGoPolicy>,
    katago_profile: String,
    // 思考会话
    think: Option<ThinkSession>,
    black_mcts: Option<Mcts>,
    white_mcts: Option<Mcts>,
    seed: u64,
    move_log: Vec<(u16, String)>, // (着法, 解说)
}

struct ThinkSession {
    for_side: Color,
    done: bool,
    result_mv: u16,
    winrate: f32,
    visits_done: u32,
    visits_target: u32,
    comment: String,
    pv: Vec<u16>,
}

static mut ENGINE: Option<Engine> = None;

fn with_engine<T>(f: impl FnOnce(&mut Engine) -> T) -> Result<T, String> {
    unsafe {
        match ENGINE.as_mut() {
            Some(eng) => Ok(f(eng)),
            None => Err("引擎未初始化".into()),
        }
    }
}

// ---------------- mini JSON 读取（扁平对象/数组） ----------------

mod minijson {
    /// 从 JSON 字符串提取顶层字符串字段
    pub fn get_str(json: &str, key: &str) -> Option<String> {
        let pat = format!("\"{key}\"");
        let mut pos = 0;
        while let Some(p) = json[pos..].find(&pat) {
            let at = pos + p + pat.len();
            let rest = json[at..].trim_start();
            if rest.starts_with(':') {
                let rest = rest[1..].trim_start();
                if rest.starts_with('"') {
                    let mut out = String::new();
                    let b: Vec<char> = rest.chars().collect();
                    let mut i = 1;
                    while i < b.len() {
                        match b[i] {
                            '\\' => {
                                if i + 1 < b.len() {
                                    match b[i + 1] {
                                        'n' => out.push('\n'),
                                        't' => out.push('\t'),
                                        c => out.push(c),
                                    }
                                    i += 2;
                                    continue;
                                }
                            }
                            '"' => return Some(out),
                            c => out.push(c),
                        }
                        i += 1;
                    }
                    return Some(out);
                }
            }
            pos = pos + p + pat.len();
        }
        None
    }

    /// 提取顶层数值字段
    pub fn get_num(json: &str, key: &str) -> Option<f64> {
        let pat = format!("\"{key}\"");
        let mut pos = 0;
        while let Some(p) = json[pos..].find(&pat) {
            let at = pos + p + pat.len();
            let rest = json[at..].trim_start();
            if let Some(r) = rest.strip_prefix(':') {
                let r = r.trim_start();
                let end = r.find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E')).unwrap_or(r.len());
                if end > 0 {
                    return r[..end].parse().ok();
                }
            }
            pos = pos + p + pat.len();
        }
        None
    }

    /// 提取数字数组字段
    pub fn get_arr(json: &str, key: &str) -> Option<Vec<f64>> {
        let pat = format!("\"{key}\"");
        let mut pos = 0;
        while let Some(p) = json[pos..].find(&pat) {
            let at = pos + p + pat.len();
            let rest = json[at..].trim_start();
            if let Some(r) = rest.strip_prefix(':') {
                let r = r.trim_start();
                if let Some(r) = r.strip_prefix('[') {
                    let end = r.find(']')?;
                    let inner = &r[..end];
                    let mut v = Vec::new();
                    for tok in inner.split(',') {
                        let t = tok.trim();
                        if !t.is_empty() {
                            if let Ok(x) = t.parse() { v.push(x); }
                        }
                    }
                    return Some(v);
                }
            }
            pos = pos + p + pat.len();
        }
        None
    }
}

// ---------------- 输出 JSON 构造 ----------------

fn esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

fn state_json(eng: &Engine) -> String {
    let g = &eng.game;
    let b = &g.board;
    let n = b.points();
    let mut stones = String::with_capacity(n * 2);
    let snap = b.stone_snapshot();
    for p in 0..n {
        stones.push_str(&snap[p].to_string());
        if p + 1 < n { stones.push(','); }
    }
    let moves: Vec<String> = g.moves.iter().map(|&m| {
        if m == PASS { "\"pass\"".into() } else { format!("\"{}\"", b.coord(m)) }
    }).collect();
    let phase = match g.phase() {
        Phase::Playing => "playing",
        Phase::Scoring => "scoring",
        Phase::Resigned(_) => "resigned",
        Phase::Finished => "finished",
    };
    let winner = match g.phase() {
        Phase::Resigned(w) => format!("{}", if w == Color::Black { "\"black\"" } else { "\"white\"" }),
        _ => "null".to_string(),
    };
    let last = g.last_move().map(|m| if m == PASS { "\"pass\"".to_string() } else { format!("\"{}\"", b.coord(m)) }).unwrap_or("null".into());
    format!(
        r#"{{"size":{},"komi":{},"handicap":{},"toMove":"{}","phase":"{}","winner":{},"lastMove":{},"moveNum":{},"stones":[{}],"moves":[{}],"capBlack":{},"capWhite":{},"rules":"{}"}}"#,
        b.size(), g.rules.komi, g.rules.handicap,
        if g.to_move == Color::Black { "black" } else { "white" },
        phase, winner, last, g.moves.len(),
        stones, moves.join(","),
        b.captured_by(Color::Black), b.captured_by(Color::White),
        esc(&g.rules.describe()),
    )
}

// ---------------- API ----------------

fn out(s: String) -> *mut u8 {
    let bytes = s.into_bytes();
    unsafe {
        let ptr = alloc(bytes.len() + 1);
        let slice = core::slice::from_raw_parts_mut(ptr, bytes.len() + 1);
        slice[..bytes.len()].copy_from_slice(&bytes);
        slice[bytes.len()] = 0;
        ptr
    }
}

fn cstr(ptr: *const u8) -> String {
    unsafe {
        let mut len = 0;
        while *ptr.add(len) != 0 { len += 1; }
        let slice = core::slice::from_raw_parts(ptr, len);
        String::from_utf8_lossy(slice).into_owned()
    }
}

#[no_mangle]
pub extern "C" fn api_new_game(json_ptr: *const u8) -> *mut u8 {
    let cfg = cstr(json_ptr);
    let size = minijson::get_num(&cfg, "size").unwrap_or(19.0) as u8;
    let komi = minijson::get_num(&cfg, "komi").unwrap_or(7.5) as f32;
    let rules_name = minijson::get_str(&cfg, "rules").unwrap_or_else(|| "chinese".into());
    let handicap = minijson::get_num(&cfg, "handicap").unwrap_or(0.0) as u8;
    let visits = minijson::get_num(&cfg, "visits").unwrap_or(3000.0) as u32;
    let seed = minijson::get_num(&cfg, "seed").unwrap_or(42.0) as u64;
    let mut rules = Rules::preset_by_name(&rules_name, size);
    rules.komi = komi;
    rules.handicap = handicap;
    let parse_spec = |key: &str| -> PlayerSpec {
        let kind = minijson::get_str(&cfg, key).unwrap_or_else(|| "rules".into());
        let name = minijson::get_str(&cfg, &format!("{key}Name")).unwrap_or_else(|| kind.clone());
        match kind.as_str() {
            "neural" => PlayerSpec::Neural { visits, time_ms: 0, name },
            "katago" => PlayerSpec::KataGo { visits, time_ms: 0, name },
            "llm" => PlayerSpec::Llm { name },
            "human" => PlayerSpec::Human { name },
            "random" => PlayerSpec::Random { name },
            _ => PlayerSpec::Rules { visits, time_ms: 0, name },
        }
    };
    let engine = Engine {
        game: Game::new(rules),
        black_spec: parse_spec("black"),
        white_spec: parse_spec("white"),
        visits,
        neural: None,
        katago: None,
        katago_profile: minijson::get_str(&cfg, "katagoProfile").unwrap_or_else(|| "rank_9d".into()),
        think: None,
        black_mcts: None,
        white_mcts: None,
        seed,
        move_log: Vec::new(),
    };
    let resp = state_json(&engine);
    unsafe { ENGINE = Some(engine); }
    out(resp)
}

#[no_mangle]
pub extern "C" fn api_state(_json_ptr: *const u8) -> *mut u8 {
    match with_engine(|e| state_json(e)) {
        Ok(s) => out(s),
        Err(e) => out(format!(r#"{{"error":"{}"}}"#, esc(&e))),
    }
}

#[no_mangle]
pub extern "C" fn api_play(json_ptr: *const u8) -> *mut u8 {
    let req = cstr(json_ptr);
    let coord = minijson::get_str(&req, "move").unwrap_or_else(|| "pass".into());
    let resp = with_engine(|e| {
        let size = e.game.board.size();
        let mv = if coord == "pass" { PASS } else {
            match Board::parse_coord(size, &coord) {
                Some(p) => p,
                None => return format!(r#"{{"ok":false,"error":"坐标无法解析: {}"}}"#, esc(&coord)),
            }
        };
        match e.game.play(mv) {
            Ok(info) => {
                e.move_log.push((mv, String::new()));
                if let Some(pol) = e.katago.as_mut() {
                    pol.ctx.push(mv, e.game.board.clone());
                }
                format!(r#"{{"ok":true,"captured":{},"phase":"{}"}}"#,
                    info.captured,
                    if e.game.is_over() { "over" } else { "playing" })
            }
            Err(err) => format!(r#"{{"ok":false,"error":"{}"}}"#, esc(err.describe())),
        }
    });
    match resp {
        Ok(s) => out(s),
        Err(e) => out(format!(r#"{{"error":"{}"}}"#, esc(&e))),
    }
}

#[no_mangle]
pub extern "C" fn api_llm_prompt(_json_ptr: *const u8) -> *mut u8 {
    // 供 JS 调真实 LLM：返回提示词 + naive 建议
    match with_engine(|e| {
        let prompt = crate::engine::llm::build_prompt(&e.game);
        let mut naive = NaivePlayer::new(e.seed.wrapping_add(e.game.moves.len() as u64 * 7919));
        let sug = naive.genmove(&e.game);
        let sug_coord = if sug == PASS { "pass".into() } else { e.game.board.coord(sug) };
        format!(r#"{{"prompt":"{}","suggestion":"{}"}}"#, esc(&prompt), sug_coord)
    }) {
        Ok(s) => out(s),
        Err(e) => out(format!(r#"{{"error":"{}"}}"#, esc(&e))),
    }
}

/// 开始一次思考（分步）。JS 随后反复调用 api_think_step。
#[no_mangle]
pub extern "C" fn api_think_start(_json_ptr: *const u8) -> *mut u8 {
    match with_engine(|e| {
        if e.game.is_over() {
            return format!(r#"{{"done":true,"move":"pass","reason":"对局已结束"}}"#);
        }
        let side = e.game.to_move;
        let spec = if side == Color::Black { e.black_spec.clone() } else { e.white_spec.clone() };
        let visits = match &spec {
            PlayerSpec::Rules { visits, .. } | PlayerSpec::Neural { visits, .. } | PlayerSpec::KataGo { visits, .. } => (*visits).max(32),
            _ => 1, // naive/llm/random：一步出结果
        };
        e.think = Some(ThinkSession {
            for_side: side,
            done: false,
            result_mv: PASS,
            winrate: 0.5,
            visits_done: 0,
            visits_target: visits,
            comment: String::new(),
            pv: Vec::new(),
        });
        format!(r#"{{"done":false,"visitsTarget":{}}}"#, visits)
    }) {
        Ok(s) => out(s),
        Err(e) => out(format!(r#"{{"error":"{}"}}"#, esc(&e))),
    }
}

/// 跑一个时间片的思考。step_visits：本片迭代数上限（JS 控制节奏）。
#[no_mangle]
pub extern "C" fn api_think_step(json_ptr: *const u8) -> *mut u8 {
    let req = cstr(json_ptr);
    let slice = minijson::get_num(&req, "visits").unwrap_or(64.0) as u32;
    match with_engine(|e| {
        let Some(sess) = &mut e.think else {
            return format!(r#"{{"error":"没有进行中的思考会话"}}"#);
        };
        if sess.done {
            return think_result_json(e);
        }
        let side = sess.for_side;
        let spec = if side == Color::Black { e.black_spec.clone() } else { e.white_spec.clone() };
        match &spec {
            PlayerSpec::Human { name } => {
                sess.done = true;
                sess.comment = format!("等待 {name} 落子");
                return format!(r#"{{"done":true,"needHuman":true}}"#);
            }
            PlayerSpec::Random { .. } => {
                let legal = e.game.legal_moves();
                let idx = (e.seed.wrapping_add(e.game.moves.len() as u64 * 6364136223846793005)) % legal.len() as u64;
                sess.result_mv = legal[idx as usize];
                sess.done = true;
                sess.comment = "随机落子".into();
                return think_result_json(e);
            }
            PlayerSpec::Llm { name } => {
                // Web 端：先给 naive 建议（JS 可选择调真 LLM 后 play）
                let mut naive = NaivePlayer::new(e.seed.wrapping_add(e.game.moves.len() as u64 * 2654435761));
                let mv = naive.genmove(&e.game);
                sess.result_mv = mv;
                sess.done = true;
                sess.comment = format!("{}（naive 内核）{}", name, naive.last_comment);
                return think_result_json(e);
            }
            _ => {}
        }
        // MCTS 类（rules / neural / katago）
        let target = sess.visits_target;
        let komi = e.game.rules.komi;
        let seed = e.seed;
        let ko = e.game.infos.last().and_then(|i| i.simple_ko);
        let tree_slot = if side == Color::Black { &mut e.black_mcts } else { &mut e.white_mcts };
        // 会话内树：与局面同步（重用）
        let need_new = match tree_slot {
            Some(t) => {
                let (b, c, _) = t.position();
                b.hash() != e.game.board.hash() || c != e.game.to_move
            }
            None => true,
        };
        if need_new {
            let opts = MctsOpts {
                max_visits: target,
                max_time_ms: u64::MAX, // wasm 下 JS 控节奏
                komi,
                ..MctsOpts::default()
            };
            *tree_slot = Some(Mcts::new(e.game.board.clone(), e.game.to_move, ko, opts, seed));
        }
        let tree = tree_slot.as_mut().unwrap();
        // 策略源
        match &spec {
            PlayerSpec::Neural { name, .. } => match e.neural.as_mut() {
                Some(net) => {
                    let mut holder = NeuralHolder { net };
                    let done = tree.search(&mut holder, slice.min(target - sess.visits_done));
                    sess.visits_done += done;
                }
                None => {
                    sess.done = true;
                    sess.comment = format!("{}：未加载自学习网络权重（退化规则引擎已思考）", name);
                    let mut nop = NoPolicy;
                    let done = tree.search(&mut nop, slice.min(target - sess.visits_done));
                    sess.visits_done += done;
                }
            },
            PlayerSpec::KataGo { name, .. } => match e.katago.as_mut() {
                Some(pol) => {
                    let done = tree.search(pol, slice.min(target - sess.visits_done));
                    sess.visits_done += done;
                }
                None => {
                    sess.done = true;
                    sess.comment = format!("{}：未加载 KataGo 模型（退化规则引擎已思考）", name);
                    let mut nop = NoPolicy;
                    let done = tree.search(&mut nop, slice.min(target - sess.visits_done));
                    sess.visits_done += done;
                }
            },
            _ => {
                let mut nop = NoPolicy;
                let done = tree.search(&mut nop, slice.min(target - sess.visits_done));
                sess.visits_done += done;
            }
        }
        if sess.visits_done >= target {
            sess.done = true;
        }
        if sess.done {
            let tree_ref = tree_slot.as_ref().unwrap();
            let (mv, wr, pv) = tree_ref.best_move();
            sess.result_mv = mv;
            sess.winrate = wr;
            sess.pv = pv;
            sess.comment = format!("评估胜率 {:.1}%", wr * 100.0);
        }
        think_result_json(e)
    }) {
        Ok(s) => out(s),
        Err(e) => out(format!(r#"{{"error":"{}"}}"#, esc(&e))),
    }
}

fn think_result_json(e: &Engine) -> String {
    let sess = e.think.as_ref().unwrap();
    let coord = if sess.result_mv == PASS { "pass".to_string() } else { e.game.board.coord(sess.result_mv) };
    format!(
        r#"{{"done":{},"move":"{}","mvIndex":{},"winrate":{:.4},"visits":{},"visitsTarget":{},"comment":"{}","pv":[{}]}}"#,
        sess.done, coord, sess.result_mv,
        sess.winrate, sess.visits_done, sess.visits_target,
        esc(&sess.comment),
        sess.pv.iter().map(|&p| if p == PASS { "\"pass\"".to_string() } else { format!("\"{}\"", e.game.board.coord(p)) })
            .collect::<Vec<_>>().join(","),
    )
}

struct NeuralHolder<'a> {
    net: &'a mut NeuralNet,
}

impl<'a> crate::engine::mcts::PolicySource for NeuralHolder<'a> {
    fn evaluate(&mut self, board: &Board, to_move: Color, ko: Option<u16>)
        -> Option<crate::engine::mcts::PolicyValue> {
        Some(self.net.eval_position(board, to_move, ko))
    }
}

#[no_mangle]
pub extern "C" fn api_think_commit(_json_ptr: *const u8) -> *mut u8 {
    // 提交思考结果着法
    match with_engine(|e| {
        let Some(sess) = e.think.take() else {
            return format!(r#"{{"error":"没有思考会话"}}"#);
        };
        let mv = if sess.for_side != e.game.to_move {
            return format!(r#"{{"error":"轮走方已改变"}}"#);
        } else if e.game.check_legal(sess.result_mv).is_ok() {
            sess.result_mv
        } else {
            let legal = e.game.legal_moves();
            legal.first().copied().unwrap_or(PASS)
        };
        match e.game.play(mv) {
            Ok(info) => {
                e.move_log.push((mv, sess.comment.clone()));
                if let Some(pol) = e.katago.as_mut() {
                    pol.ctx.push(mv, e.game.board.clone());
                }
                format!(r#"{{"ok":true,"move":"{}","captured":{},"winrate":{:.4},"comment":"{}"}}"#,
                    if mv == PASS { "pass".to_string() } else { e.game.board.coord(mv) },
                    info.captured, sess.winrate, esc(&sess.comment))
            }
            Err(err) => format!(r#"{{"ok":false,"error":"{}"}}"#, esc(err.describe())),
        }
    }) {
        Ok(s) => out(s),
        Err(e) => out(format!(r#"{{"error":"{}"}}"#, esc(&e))),
    }
}

#[no_mangle]
pub extern "C" fn api_estimate(json_ptr: *const u8) -> *mut u8 {
    let req = cstr(json_ptr);
    let n = minijson::get_num(&req, "playouts").unwrap_or(40.0) as u32;
    match with_engine(|e| {
        let est = estimate(&e.game, n.max(4), e.seed);
        let mut own = String::new();
        for p in 0..e.game.board.points() {
            own.push_str(&format!("{:.3}", est.black_owner[p]));
            if p + 1 < e.game.board.points() { own.push(','); }
        }
        let dead: Vec<String> = est.dead_stones.iter().map(|&p| format!("\"{}\"", e.game.board.coord(p))).collect();
        format!(r#"{{"scoreMean":{:.2},"blackWinrate":{:.4},"ownership":[{}],"dead":[{}]}}"#,
            est.score_mean, est.black_winrate, own, dead.join(","))
    }) {
        Ok(s) => out(s),
        Err(e) => out(format!(r#"{{"error":"{}"}}"#, esc(&e))),
    }
}

#[no_mangle]
pub extern "C" fn api_score(json_ptr: *const u8) -> *mut u8 {
    let req = cstr(json_ptr);
    let dead = minijson::get_arr(&req, "dead").unwrap_or_default();
    match with_engine(|e| {
        let size = e.game.board.size();
        let dead_pts: Vec<u16> = dead.iter()
            .filter_map(|&c| {
                let v = c as i64;
                if v < 0 { None } else { Some(v as u16) }
            })
            .collect();
        // dead 传坐标字符串数组更友好——这里同时支持索引；JS 端传字符串列表时用 get_str 循环
        let s = final_score(&e.game, &dead_pts);
        format!(r#"{{"result":"{}","black":{:.1},"white":{:.1},"margin":{:.1},"winner":{},"detail":"{}"}}"#,
            esc(&s.describe()), s.black, s.white, s.margin,
            match s.winner { Some(Color::Black) => "\"black\"", Some(Color::White) => "\"white\"", _ => "null" },
            esc(&s.detail))
    }) {
        Ok(s) => out(s),
        Err(e) => out(format!(r#"{{"error":"{}"}}"#, esc(&e))),
    }
}

#[no_mangle]
pub extern "C" fn api_sgf(_json_ptr: *const u8) -> *mut u8 {
    match with_engine(|e| {
        let bn = e.black_spec.name();
        let wn = e.white_spec.name();
        let result = match e.game.phase() {
            Phase::Resigned(w) => if w == Color::Black { "B+R".to_string() } else { "W+R".to_string() },
            _ => String::new(),
        };
        game_to_sgf(&e.game, bn, wn, &result)
    }) {
        Ok(s) => out(format!(r#"{{"sgf":"{}"}}"#, esc(&s))),
        Err(e) => out(format!(r#"{{"error":"{}"}}"#, esc(&e))),
    }
}

#[no_mangle]
pub extern "C" fn api_load_katago(bytes_ptr: *const u8, len: usize) -> *mut u8 {
    unsafe {
        let data = core::slice::from_raw_parts(bytes_ptr, len);
        match with_engine(|e| {
            match KataGoModel::load_gz_bytes(data) {
                Ok(m) => {
                    let desc = format!("{} v{} · 通道{} · 参数{:.1}M",
                        m.name, m.version, m.trunk_c, m.param_count() as f64 / 1e6);
                    let ctx = GameContext::new(e.game.rules.clone());
                    let profile = e.katago_profile.clone();
                    e.katago = Some(KataGoPolicy::new(m, ctx, &profile));
                    format!(r#"{{"ok":true,"model":"{}"}}"#, esc(&desc))
                }
                Err(err) => format!(r#"{{"ok":false,"error":"{}"}}"#, esc(&err)),
            }
        }) {
            Ok(s) => out(s),
            Err(e) => out(format!(r#"{{"error":"{}"}}"#, esc(&e))),
        }
    }
}

#[no_mangle]
pub extern "C" fn api_load_net(bytes_ptr: *const u8, len: usize) -> *mut u8 {
    unsafe {
        let data = core::slice::from_raw_parts(bytes_ptr, len);
        match with_engine(|e| {
            match NeuralNet::load_bytes(data) {
                Ok(net) => {
                    let desc = net.save_prelude();
                    e.neural = Some(net);
                    format!(r#"{{"ok":true,"model":"{}"}}"#, esc(&desc))
                }
                Err(err) => format!(r#"{{"ok":false,"error":"{}"}}"#, esc(&err)),
            }
        }) {
            Ok(s) => out(s),
            Err(e) => out(format!(r#"{{"error":"{}"}}"#, esc(&e))),
        }
    }
}

/// 大文件上传：JS 先 ensure_upload_capacity(total)，再 upload_bytes 分块写入，
/// 最后 upload_finish_katago / upload_finish_net 解析。绕开 32MB JSON arena。
static mut PRE_GROW_END: usize = 0;

#[no_mangle]
pub extern "C" fn ensure_upload_capacity(total: usize) -> u32 {
    // 布局（线性内存）：
    //   [0 .. PRE_GROW_END)      旧内存：静态数据 + JSON arena + std 堆（dlmalloc 从中向上长）
    //   [PRE_GROW_END .. end-1MB)  新扩空间：std 堆继续增长（解压 107MB + 权重 107MB 都在这）
    //   [end-1MB .. end)          保留（安全缝）
    //   上传区：JS 直接写 → 位于【绝对末尾往回 total 字节】（end -= total 对齐 64K）
    // 预留总量 = total(上传) + total*2.5(解压+权重+堆开销) + 64MB
    unsafe {
        let cur_bytes = core::arch::wasm32::memory_size(0) * 65536;
        PRE_GROW_END = cur_bytes;
        UPLOAD_TOTAL = total;
        let need_bytes = cur_bytes + total * 4 + (64 << 20);
        let need_pages = (need_bytes + 65535) / 65536;
        let cur_pages = core::arch::wasm32::memory_size(0);
        if need_pages > cur_pages {
            match core::arch::wasm32::memory_grow(0, need_pages - cur_pages) {
                usize::MAX => return 0,
                _ => {}
            }
        }
        1
    }
}

static mut UPLOAD_POS: usize = 0;
static mut UPLOAD_BASE: usize = 0;
static mut UPLOAD_TOTAL: usize = 0;

#[no_mangle]
pub unsafe extern "C" fn upload_begin() {
    UPLOAD_POS = 0;
    // 上传区起点 = 绝对末尾往回 64KB 对齐的 total 字节处（与堆增长区完全隔离）
    let end = core::arch::wasm32::memory_size(0) * 65536;
    let total_pages = (UPLOAD_TOTAL + 65535) / 65536;
    UPLOAD_BASE = end - total_pages * 65536;
}

/// 把 JS 线性内存 [ptr, ptr+len) 的数据标记为上传数据（JS 已直接写入）
#[no_mangle]
pub unsafe extern "C" fn upload_chunk(ptr: *const u8, len: usize) {
    UPLOAD_POS += len;
}

#[no_mangle]
pub unsafe extern "C" fn uploaded_len() -> usize {
    UPLOAD_POS
}

/// 用刚上传的数据（位于 wasm 内存 upload 区）解析 KataGo 模型。
/// JS 侧流程：ensure_upload_capacity → 把文件写到 wasm 内存 upload_start()
/// 返回的指针处 → upload_finish_katago。
/// 注意：upload 区在【线性内存当前末尾】（绝对地址），与 32MB JSON arena 完全分离。
/// 返回上传区起始地址（必须在 upload_begin 之后调用；JS 每帧重取防 detach）
#[no_mangle]
pub unsafe extern "C" fn upload_start() -> *mut u8 {
    if UPLOAD_BASE == 0 {
        let end = core::arch::wasm32::memory_size(0) * 65536;
        let total_pages = (UPLOAD_TOTAL + 65535) / 65536;
        UPLOAD_BASE = end - total_pages * 65536;
    }
    UPLOAD_BASE as *mut u8
}

#[no_mangle]
pub unsafe extern "C" fn upload_finish_katago() -> *mut u8 {
    // upload_start 返回的是当时末尾；期间 std 堆可能增长导致 memory_size 变化，
    // 但我们记录起始地址
    let base = UPLOAD_BASE;
    let data = core::slice::from_raw_parts(base as *const u8, UPLOAD_POS);
    UPLOAD_POS = 0;
    match with_engine(|e| {
        match KataGoModel::load_gz_bytes(data) {
            Ok(m) => {
                let desc = format!("{} v{} · 通道{} · 参数{:.1}M",
                    m.name, m.version, m.trunk_c, m.param_count() as f64 / 1e6);
                let ctx = GameContext::new(e.game.rules.clone());
                let profile = e.katago_profile.clone();
                e.katago = Some(KataGoPolicy::new(m, ctx, &profile));
                format!(r#"{{"ok":true,"model":"{}"}}"#, esc(&desc))
            }
            Err(err) => format!(r#"{{"ok":false,"error":"{}"}}"#, esc(&err)),
        }
    }) {
        Ok(s) => out(s),
        Err(e) => out(format!(r#"{{"error":"{}"}}"#, esc(&e))),
    }
}

#[no_mangle]
pub unsafe extern "C" fn upload_finish_net() -> *mut u8 {
    let base = UPLOAD_BASE;
    let data = core::slice::from_raw_parts(base as *const u8, UPLOAD_POS);
    UPLOAD_POS = 0;
    match with_engine(|e| {
        match NeuralNet::load_bytes(data) {
            Ok(net) => {
                let desc = net.save_prelude();
                e.neural = Some(net);
                format!(r#"{{"ok":true,"model":"{}"}}"#, esc(&desc))
            }
            Err(err) => format!(r#"{{"ok":false,"error":"{}"}}"#, esc(&err)),
        }
    }) {
        Ok(s) => out(s),
        Err(e) => out(format!(r#"{{"error":"{}"}}"#, esc(&e))),
    }
}

#[no_mangle]
pub extern "C" fn api_resign(_json_ptr: *const u8) -> *mut u8 {
    match with_engine(|e| {
        let loser = e.game.to_move;
        e.game.resign(loser);
        state_json(e)
    }) {
        Ok(s) => out(s),
        Err(e) => out(format!(r#"{{"error":"{}"}}"#, esc(&e))),
    }
}

#[no_mangle]
pub extern "C" fn api_undo(_json_ptr: *const u8) -> *mut u8 {
    match with_engine(|e| {
        if e.game.undo() {
            e.black_mcts = None;
            e.white_mcts = None;
            state_json(e)
        } else {
            format!(r#"{{"error":"无棋可悔"}}"#)
        }
    }) {
        Ok(s) => out(s),
        Err(e) => out(format!(r#"{{"error":"{}"}}"#, esc(&e))),
    }
}


