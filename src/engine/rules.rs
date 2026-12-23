//! 规则集配置：劫制、自杀、计分制、贴目、让子摆位。
//! 一切以 docs/RULES_ANALYSIS.md 的考据为准。


#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum KoRule {
    /// 简单劫：仅禁止立即回提重现上一手前局面（日本规则 1989）
    Simple,
    /// 位置超劫：禁止重现任何历史局面（中国规则 2002）
    PositionalSuperko,
    /// 情景超劫：禁止重现 (局面, 轮走方) 二元组（AGA/英美）
    SituationalSuperko,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ScoringSystem {
    /// 中国规则·数子法（活子+独占空），删死子后计
    Area,
    /// 日本规则·数目法（围空+提子），删死子后计
    Territory,
    /// Tromp-Taylor：数子法，不删死子（实战提净），自杀合法
    TrompTaylor,
}

#[derive(Clone, Debug)]
pub struct Rules {
    pub size: u8,
    pub komi: f32,
    pub ko_rule: KoRule,
    pub allow_suicide: bool,
    pub scoring: ScoringSystem,
    /// 让子数（0 = 无让子）
    pub handicap: u8,
    /// 中国规则让子棋：黑贴还白 让子数×0.5 子（可关闭）
    pub handicap_compensation: bool,
}

impl Default for Rules {
    fn default() -> Rules {
        Rules::chinese(19)
    }
}

impl Rules {
    pub fn chinese(size: u8) -> Rules {
        Rules { size, komi: 7.5, ko_rule: KoRule::PositionalSuperko, allow_suicide: false, scoring: ScoringSystem::Area, handicap: 0, handicap_compensation: true }
    }
    pub fn japanese(size: u8) -> Rules {
        Rules { size, komi: 6.5, ko_rule: KoRule::Simple, allow_suicide: false, scoring: ScoringSystem::Territory, handicap: 0, handicap_compensation: false }
    }
    pub fn tromp_taylor(size: u8) -> Rules {
        Rules { size, komi: 7.5, ko_rule: KoRule::PositionalSuperko, allow_suicide: true, scoring: ScoringSystem::TrompTaylor, handicap: 0, handicap_compensation: false }
    }
    /// 应氏规则近似：贴 8 点 + 数子法 + 位置超劫。
    /// 注意：应氏「变穷打劫」特殊劫规未完整实现，UI 会标注（RULES_ANALYSIS §9.4）。
    pub fn ing_approx(size: u8) -> Rules {
        Rules { size, komi: 8.0, ko_rule: KoRule::PositionalSuperko, allow_suicide: false, scoring: ScoringSystem::Area, handicap: 0, handicap_compensation: true }
    }

    pub fn preset_by_name(name: &str, size: u8) -> Rules {
        match name.to_ascii_lowercase().as_str() {
            "japanese" | "jp" | "日本" => Rules::japanese(size),
            "tromp-taylor" | "tt" | "计算机" => Rules::tromp_taylor(size),
            "ing" | "应氏" => Rules::ing_approx(size),
            _ => Rules::chinese(size),
        }
    }

    /// 有效贴目（目数口径；让子补偿按中国规则：黑贴还 n×0.5 子 = n 目）
    pub fn effective_komi(&self) -> f32 {
        let mut k = self.komi;
        if self.handicap > 0 && self.handicap_compensation {
            // 贴还给白方（黑方的债务）→ 相当于增加白方所得
            k += self.handicap as f32 * 0.5 * 2.0;
        }
        k
    }

    pub fn describe(&self) -> String {
        let rule_name = match self.scoring {
            ScoringSystem::Area => "中国规则·数子法",
            ScoringSystem::Territory => "日本规则·数目法",
            ScoringSystem::TrompTaylor => "Tromp-Taylor",
        };
        let ko = match self.ko_rule {
            KoRule::Simple => "简单劫",
            KoRule::PositionalSuperko => "位置超劫",
            KoRule::SituationalSuperko => "情景超劫",
        };
        format!(
            "{}路 · {} · {} · 贴{}目 · 自杀{} · {}",
            self.size, rule_name, ko, self.komi,
            if self.allow_suicide { "合法" } else { "非法" },
            if self.handicap > 0 { format!("让{}子", self.handicap) } else { "分先".into() },
        )
    }
}

/// 标准让子摆位（RULES_ANALYSIS §8 的固定摆位表，各棋院通用惯例）：
/// 2子=右上+左下；3子=+右下；4子=四角；5子=四角+天元；6子=四角+左右边星（无天元）；
/// 7子=6子+天元；8子=四角+四边星（无天元）；9子=全九星。
/// 小盘（9/13路）只有 5 星（四角+天元），最多摆 5 子。
pub fn handicap_points(size: u8, n: u8) -> Vec<u16> {
    assert!(size == 9 || size == 13 || size == 19, "unsupported size");
    let s = size as usize;
    let e = if size == 9 { 2usize } else { 3usize };   // 星位线：9路=第3线, 13/19路=第4线
    let f = s - 1 - e;                                  // 对称星位线
    let m = s / 2;                                      // 中线
    let pt = |x: usize, y: usize| (y * s + x) as u16;
    // 角星规范顺序：右上、左下、右下、左上（2/3/4 子的传统顺序）
    let corners = [pt(f, e), pt(e, f), pt(f, f), pt(e, e)];
    if size == 19 {
        let sides = [pt(e, m), pt(f, m), pt(m, f), pt(m, e)]; // 左、右、下、上边星
        let center = pt(m, m);
        match n {
            1..=4 => corners[..n as usize].to_vec(),
            5 => {
                let mut v = corners.to_vec();
                v.push(center);
                v
            }
            6 => {
                let mut v = corners.to_vec();
                v.extend_from_slice(&sides[..2]);
                v
            }
            7 => {
                let mut v = corners.to_vec();
                v.extend_from_slice(&sides[..2]);
                v.push(center);
                v
            }
            8 => {
                let mut v = corners.to_vec();
                v.extend_from_slice(&sides);
                v
            }
            _ => {
                let mut v = corners.to_vec();
                v.extend_from_slice(&sides);
                v.push(center);
                v
            }
        }
    } else {
        // 9/13 路：四角 + 天元，最多 5 子
        let center = pt(m, m);
        let k = (n as usize).min(4);
        let mut v = corners[..k].to_vec();
        if n as usize >= 5 {
            v.push(center);
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::board::Board;

    fn coord(size: u8, p: u16) -> String {
        let b = Board::new(size);
        b.coord(p)
    }

    #[test]
    fn komi_presets() {
        assert_eq!(Rules::chinese(19).komi, 7.5);
        assert_eq!(Rules::japanese(19).komi, 6.5);
        assert_eq!(Rules::tromp_taylor(19).komi, 7.5);
        assert_eq!(Rules::ing_approx(19).komi, 8.0);
        // 中国规则黑185子胜（RULES_ANALYSIS §7 验证）
        let b = 185.0f32; let w = 361.0 - b;
        assert!(b - w - 7.5 > 0.0);
        let b2 = 184.0f32; let w2 = 361.0 - b2;
        assert!(b2 - w2 - 7.5 < 0.0);
    }

    #[test]
    fn handicap_19_layouts() {
        let c = |v: &[u16]| v.iter().map(|&p| coord(19, p)).collect::<Vec<_>>();
        assert_eq!(c(&handicap_points(19, 2)), ["Q16", "D4"]);
        assert_eq!(c(&handicap_points(19, 3)), ["Q16", "D4", "Q4"]);
        assert_eq!(c(&handicap_points(19, 4)), ["Q16", "D4", "Q4", "D16"]);
        assert_eq!(c(&handicap_points(19, 5)), ["Q16", "D4", "Q4", "D16", "K10"]);
        assert_eq!(c(&handicap_points(19, 6)), ["Q16", "D4", "Q4", "D16", "D10", "Q10"]);
        assert_eq!(c(&handicap_points(19, 7)), ["Q16", "D4", "Q4", "D16", "D10", "Q10", "K10"]);
        assert_eq!(c(&handicap_points(19, 8)), ["Q16", "D4", "Q4", "D16", "D10", "Q10", "K4", "K16"]);
        assert_eq!(c(&handicap_points(19, 9)), ["Q16", "D4", "Q4", "D16", "D10", "Q10", "K4", "K16", "K10"]);
    }

    #[test]
    fn handicap_small_boards() {
        assert_eq!(handicap_points(9, 5).len(), 5);
        assert!(handicap_points(9, 6).len() <= 5); // 9路最多5星
        assert_eq!(handicap_points(13, 5).len(), 5);
        // 9路 2 子 = 右上(G7) + 左下(C3)
        let c9 = |v: &[u16]| v.iter().map(|&p| coord(9, p)).collect::<Vec<_>>();
        assert_eq!(c9(&handicap_points(9, 2)), ["G7", "C3"]);
    }

    #[test]
    fn effective_komi_handicap() {
        let mut r = Rules::chinese(19);
        r.handicap = 2;
        // 中国规则让2子贴还1子=2目 → 有效贴目 7.5+2 = 9.5
        assert!((r.effective_komi() - 9.5).abs() < 1e-6);
    }
}
