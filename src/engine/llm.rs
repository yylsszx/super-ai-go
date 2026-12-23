//! LLM 棋手：把棋盘序列化成提示词，调用 OpenAI 兼容接口（/v1/chat/completions），
//! 解析回复中的坐标落子。默认接入 naive AI（无网络/解析失败/非法着时自动回退）。
//!
//! - 原生（CLI）：curl 子进程传输（零依赖 HTTPS）
//! - Web：由 JS 层 fetch 处理（见 web/ 说明），引擎侧逻辑相同
//!
//! 可接入任意 OpenAI 兼容端点：z.ai GLM、OpenAI、DeepSeek、本地 Ollama 等。

use crate::engine::board::{Board, Color, PASS};
use crate::engine::game::Game;
use crate::engine::naive::NaivePlayer;

#[derive(Clone)]
pub struct LlmConfig {
    pub base_url: String,   // 例：https://api.z.ai/api/paas/v4 或 https://api.openai.com/v1
    pub api_key: String,
    pub model: String,      // 例：glm-4.6 / gpt-4o / deepseek-chat
    pub temperature: f32,
    /// 人格化棋手名
    pub persona: String,
}

impl Default for LlmConfig {
    fn default() -> Self {
        LlmConfig {
            base_url: String::new(),
            api_key: String::new(),
            model: String::new(),
            temperature: 0.7,
            persona: "LLM棋手".into(),
        }
    }
}

impl LlmConfig {
    pub fn is_configured(&self) -> bool {
        !self.base_url.is_empty() && !self.api_key.is_empty() && !self.model.is_empty()
    }
}

/// 把局面序列化成 LLM 提示词
pub fn build_prompt(game: &Game) -> String {
    let b = &game.board;
    let n = b.size() as usize;
    let letters = b"ABCDEFGHJKLMNOPQRST";
    let mut grid = String::new();
    // 列标
    grid.push_str("  ");
    for x in 0..n { grid.push(letters[x] as char); grid.push(' '); }
    grid.push('\n');
    for y in 0..n {
        let row = n - y;
        grid.push_str(&format!("{:2} ", row));
        for x in 0..n {
            let c = match b.color_at((y * n + x) as u16) {
                Color::Black => '●',
                Color::White => '○',
                Color::Empty => {
                    // 星位标记
                    let e = if n >= 13 { 3 } else { 2 };
                    let mid = n / 2;
                    let is_star = (x == e || x == n - 1 - e || x == mid) && (y == e || y == n - 1 - e || y == mid)
                        && ((x == mid) == (y == mid) || x == e || x == n - 1 - e || y == e || y == n - 1 - e);
                    if is_star { '·' } else { '.' }
                }
            };
            grid.push(c);
            grid.push(' ');
        }
        grid.push_str(&format!("{:2}\n", row));
    }
    let history: Vec<String> = game.moves.iter().map(|&m| {
        if m == PASS { "pass".into() } else { b.coord(m) }
    }).collect();
    let to_move = if game.to_move == Color::Black { "黑" } else { "白" };
    format!(
"你在下一盘围棋（{}路，{}，贴{}目）。你是{}，轮到你落子。
当前棋盘（●黑 ○白 ·星位）：
{grid}
历史着法：{history}
规则：字母列（跳过I）+数字行，如 Q16、D4；也可以 pass。
要求：只输出一步棋的坐标（不要其他文字），选择你最善长的一手。",
        b.size(), game.rules.describe(), game.rules.komi, to_move,
        history = history.join(" "),
    )
}

/// 从 LLM 回复中提取坐标（容错：扫描文本里的 [A-T][1-19] 模式）
pub fn parse_llm_move(reply: &str, size: u8) -> Option<u16> {
    let letters = b"ABCDEFGHJKLMNOPQRST";
    let upper = reply.to_uppercase();
    let bytes: Vec<char> = upper.chars().collect();
    for i in 0..bytes.len() {
        if let Some(col) = letters.iter().position(|&c| c as char == bytes[i]) {
            if col < size as usize && i + 1 < bytes.len() {
                let mut j = i + 1;
                let mut num = 0usize;
                while j < bytes.len() && bytes[j].is_ascii_digit() && num < 100 {
                    num = num * 10 + (bytes[j] as usize - '0' as usize);
                    j += 1;
                }
                if num >= 1 && num <= size as usize {
                    return Board::parse_coord(size, &format!("{}{}", letters[col] as char, num));
                }
            }
        }
    }
    if upper.contains("PASS") { return Some(PASS); }
    None
}

/// 构造 OpenAI 兼容请求体（手写 JSON 转义）
fn request_body(cfg: &LlmConfig, prompt: &str) -> String {
    let esc = |s: &str| s
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\r', "");
    format!(
        r#"{{"model":"{}","temperature":{},"max_tokens":16,"messages":[{{"role":"user","content":"{}"}}]}}"#,
        esc(&cfg.model), cfg.temperature, esc(prompt))
}

/// 原生 HTTP：curl 子进程（零依赖 HTTPS）
pub fn curl_post_json(url: &str, api_key: &str, body: &str, timeout_secs: u32) -> Result<String, String> {
    let full_url = format!("{}/chat/completions", url.trim_end_matches('/'));
    let out = std::process::Command::new("curl")
        .args([
            "-sS", "-m", &timeout_secs.to_string(),
            "-X", "POST", &full_url,
            "-H", "Content-Type: application/json",
            "-H", &format!("Authorization: Bearer {api_key}"),
            "-d", body,
        ])
        .output()
        .map_err(|e| format!("启动 curl 失败: {e}"))?;
    if !out.status.success() {
        return Err(format!("curl 退出码 {:?}", out.status.code()));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// 从 OpenAI 兼容响应中提取 content（最小 JSON 提取，不做完整解析）
pub fn extract_content(json: &str) -> Option<String> {
    // 找 "content":"..."（转义处理 \\n \" 等）
    let key = "\"content\":\"";
    let start = json.find(key)? + key.len();
    let bytes = json.as_bytes();
    let mut end = start;
    while end < bytes.len() {
        if bytes[end] == b'\\' { end += 2; continue; }
        if bytes[end] == b'"' { break; }
        end += 1;
    }
    let raw = &json[start..end];
    Some(raw.replace("\\n", "\n").replace("\\\"", "\"").replace("\\\\", "\\"))
}

/// LLM 棋手（含 naive 回退）
pub struct LlmPlayer {
    pub cfg: LlmConfig,
    naive: NaivePlayer,
    pub last_comment: String,
    pub llm_moves: u32,
    pub fallback_moves: u32,
}

impl LlmPlayer {
    pub fn new(cfg: LlmConfig, seed: u64) -> LlmPlayer {
        let mut naive = NaivePlayer::new(seed);
        naive.set_name(&cfg.persona);
        LlmPlayer { cfg, naive, last_comment: String::new(), llm_moves: 0, fallback_moves: 0 }
    }

    pub fn genmove(&mut self, game: &Game) -> u16 {
        self.naive.genmove(game); // 先拿 naive 建议作回退
        let fallback_note = self.naive.last_comment.clone();
        if !self.cfg.is_configured() {
            self.last_comment = format!("（naive 内核）{fallback_note}");
            self.fallback_moves += 1;
            return self.naive.last_move_hint();
        }
        let prompt = build_prompt(game);
        let body = request_body(&self.cfg, &prompt);
        match curl_post_json(&self.cfg.base_url, &self.cfg.api_key, &body, 30)
            .ok()
            .and_then(|resp| extract_content(&resp))
            .and_then(|content| parse_llm_move(&content, game.board.size()))
        {
            Some(mv) if game.check_legal(mv).is_ok() => {
                self.llm_moves += 1;
                let coord = if mv == PASS { "pass".into() } else { game.board.coord(mv) };
                self.last_comment = format!("{coord}（{}, via {}）", self.cfg.model, self.cfg.persona);
                mv
            }
            other => {
                self.fallback_moves += 1;
                let why = match other {
                    Some(mv) => format!("LLM 给了非法着 {}", mv),
                    None => "LLM 无有效回复".to_string(),
                };
                self.last_comment = format!("{why}，回退 naive：{fallback_note}");
                self.naive.last_move_hint()
            }
        }
    }
}

impl NaivePlayer {
    /// 取回最近一次 genmove 的建议着（回退用）
    pub fn last_move_hint(&self) -> u16 {
        self.last_move
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::rules::Rules;

    #[test]
    fn prompt_and_parse() {
        let g = Game::new(Rules::chinese(9));
        let p = build_prompt(&g);
        assert!(p.contains("9路"));
        assert!(p.contains("轮到你落子"));
        assert!(p.contains('·')); // 星位
        // 解析容错
        assert_eq!(parse_llm_move("我下 Q16", 19), Board::parse_coord(19, "Q16"));
        assert_eq!(parse_llm_move("D4", 19), Board::parse_coord(19, "D4"));
        assert_eq!(parse_llm_move("建议下 E5。", 9), Board::parse_coord(9, "E5"));
        assert_eq!(parse_llm_move("pass 吧", 19), Some(PASS));
        assert_eq!(parse_llm_move("I5", 19), None); // I 不存在
        assert_eq!(parse_llm_move("随便", 9), None);
        // JSON content 提取
        let resp = r#"{"choices":[{"message":{"content":"Q16"}}]}"#;
        assert_eq!(extract_content(resp).unwrap(), "Q16");
        let resp2 = r#"{"choices":[{"message":{"content":"我选\n\"C3\""}}]}"#;
        assert_eq!(extract_content(resp2).unwrap(), "我选\n\"C3\"");
    }

    #[test]
    fn llm_player_falls_back_to_naive() {
        // 未配置端点 → 全部走 naive 内核且合法
        let g = Game::new(Rules::chinese(9));
        let mut p = LlmPlayer::new(LlmConfig::default(), 7);
        let mv = p.genmove(&g);
        assert!(g.check_legal(mv).is_ok());
        assert_eq!(p.fallback_moves, 1);
        assert!(p.last_comment.contains("naive"));
    }
}
