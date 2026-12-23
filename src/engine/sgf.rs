//! SGF 棋谱导出（FF[4] 标准）。

use crate::engine::board::{Board, PASS};
use crate::engine::game::Game;
use crate::engine::rules::ScoringSystem;

/// 局面 → SGF 坐标（a..s，y=0 顶行 → 'a'，与 SGF 惯例一致）
fn sgf_coord(b: &Board, p: u16) -> String {
    if p == PASS { return "tt".into(); }
    let n = b.size() as usize;
    let x = p as usize % n;
    let y = p as usize / n;
    let cx = (b'a' + x as u8) as char;
    let cy = (b'a' + y as u8) as char;
    format!("{cx}{cy}")
}

/// SGF 属性转义
fn esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace(']', "\\]")
}

pub fn game_to_sgf(game: &Game, black_name: &str, white_name: &str, result: &str) -> String {
    let rules_tag = match game.rules.scoring {
        ScoringSystem::Area => "chinese",
        ScoringSystem::Territory => "japanese",
        ScoringSystem::TrompTaylor => "tromp-taylor",
    };
    let mut s = String::new();
    s.push_str("(;");
    s.push_str("FF[4]GM[1]CA[UTF-8]AP[super-ai-go:1.0]");
    s.push_str(&format!("SZ[{}]KM[{}]RU[{}]", game.rules.size, game.rules.komi, rules_tag));
    if game.rules.handicap > 0 {
        s.push_str(&format!("HA[{}]", game.rules.handicap));
        // 让子摆位用 AB 记录（只记初始星位，不混入对局着法）
        s.push_str("AB");
        for p in crate::engine::rules::handicap_points(game.rules.size, game.rules.handicap) {
            s.push_str(&format!("[{}]", sgf_coord(&game.board, p)));
        }
    }
    s.push_str(&format!("PB[{}]PW[{}]", esc(black_name), esc(white_name)));
    if !result.is_empty() {
        s.push_str(&format!("RE[{}]", esc(result)));
    }
    s.push('\n');
    for (i, &mv) in game.moves.iter().enumerate() {
        // 让子棋白先行；SGF 按实际轮次记录
        let color = if game.rules.handicap > 0 {
            if i % 2 == 0 { 'W' } else { 'B' }
        } else {
            if i % 2 == 0 { 'B' } else { 'W' }
        };
        s.push_str(&format!(";{}[{}]", color, sgf_coord(&game.board, mv)));
        if (i + 1) % 12 == 0 { s.push('\n'); }
    }
    s.push_str(")\n");
    s
}

/// 解析 SGF（最小实现：提取 SZ/KM 与 B[..]/W[..] 序列）——供复盘导入
pub fn sgf_to_moves(sgf: &str) -> Option<(u8, f32, Vec<(char, u16)>)> {
    let sz = extract_num(sgf, "SZ")? as u8;
    let km = extract_num(sgf, "KM").unwrap_or(7.5) as f32;
    let mut moves = Vec::new();
    // 简单扫描 ;B[xx] / ;W[xx] / ;B[] 形式
    let bytes: Vec<char> = sgf.chars().collect();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == ';' && i + 1 < bytes.len() && (bytes[i + 1] == 'B' || bytes[i + 1] == 'W') {
            let c = bytes[i + 1];
            if i + 2 < bytes.len() && bytes[i + 2] == '[' {
                // 找闭括号
                let mut j = i + 3;
                let mut coord = String::new();
                while j < bytes.len() && bytes[j] != ']' {
                    coord.push(bytes[j]);
                    j += 1;
                }
                let mv = if coord == "tt" || coord.is_empty() {
                    PASS
                } else {
                    let mut it = coord.chars();
                    let x = it.next()? as u8 - b'a';
                    let y = it.next()? as u8 - b'a';
                    ((y as usize) * sz as usize + x as usize) as u16
                };
                moves.push((c, mv));
                i = j;
            }
        }
        i += 1;
    }
    Some((sz, km, moves))
}

fn extract_num(s: &str, tag: &str) -> Option<f64> {
    let pat = format!("{tag}[");
    if let Some(pos) = s.find(&pat) {
        let rest = &s[pos + pat.len()..];
        if let Some(end) = rest.find(']') {
            return rest[..end].parse().ok();
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::rules::Rules;

    #[test]
    fn sgf_roundtrip() {
        let mut g = Game::new(Rules::chinese(9));
        g.play(Board::parse_coord(9, "C7").unwrap()).unwrap();
        g.play(Board::parse_coord(9, "G7").unwrap()).unwrap();
        g.play(PASS).unwrap();
        g.play(PASS).unwrap();
        let sgf = game_to_sgf(&g, "黑方", "白方", "B+R");
        assert!(sgf.contains("SZ[9]KM[7.5]"));
        assert!(sgf.contains(";B[cc]"));
        assert!(sgf.contains(";W[gc]"));
        assert!(sgf.contains("RE[B+R]"));
        // 回读
        let (sz, km, moves) = sgf_to_moves(&sgf).unwrap();
        assert_eq!(sz, 9);
        assert!((km - 7.5).abs() < 1e-6);
        assert_eq!(moves.len(), 4);
        assert_eq!(moves[0], ('B', Board::parse_coord(9, "C7").unwrap()));
        assert_eq!(moves[2], ('B', PASS));
        // C7 → SGF cc：x=2('c'), y=19-7=2... 9路 C7: x=2, y=9-7=2 → 'c''c' ✓
        assert_eq!(moves[0].1, (2 * 9 + 2) as u16);
    }
}
