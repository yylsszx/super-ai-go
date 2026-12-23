//! 棋盘核心：棋串（chain）、气（liberty）、提子、Zobrist 哈希。
//!
//! 设计要点（对应 docs/RULES_ANALYSIS.md §2/§3/§13）：
//! - 棋串用环形链表 + 竞技场（arena）表示，合并 O(1)；
//! - 气数增量维护；己方合并后的气用一次受限洪泛精确重算（避免并集去重错误）；
//! - 提子顺序：先给所有相邻对方串 -1 气，再**同时**移除气为 0 的对方串（规则要求），
//!   最后才判定己方自杀（由调用方用 O(1) 精确预检完成）；
//! - Zobrist 哈希增量维护，供劫/超劫与置换表使用。

use std::collections::HashMap;
use std::sync::OnceLock;

pub const MAX_SIZE: usize = 19;
pub const MAX_P: usize = MAX_SIZE * MAX_SIZE; // 361
pub const PASS: u16 = u16::MAX;               // 虚手哨兵（不是合法点位索引）
const MAX_CHAINS: usize = 2048;
const NO_CHAIN: u16 = u16::MAX;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Color {
    Empty = 0,
    Black = 1,
    White = 2,
}

impl Color {
    #[inline]
    pub fn to_u8(self) -> u8 {
        self as u8
    }
    #[inline]
    pub fn from_u8(v: u8) -> Color {
        match v {
            1 => Color::Black,
            2 => Color::White,
            _ => Color::Empty,
        }
    }
    #[inline]
    pub fn opposite(self) -> Color {
        match self {
            Color::Black => Color::White,
            Color::White => Color::Black,
            Color::Empty => Color::Empty,
        }
    }
    /// 棋手索引：黑=0 白=1（用于提子计数等数组）
    #[inline]
    pub fn player_idx(self) -> usize {
        (self as usize) - 1
    }
    pub fn from_char(c: char) -> Option<Color> {
        match c {
            'b' | 'B' => Some(Color::Black),
            'w' | 'W' => Some(Color::White),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Color::Black => "黑",
            Color::White => "白",
            Color::Empty => "空",
        }
    }
}

#[derive(Clone, Copy)]
struct Chain {
    color: u8,
    size: u16,
    head: u16,
    libs: u32,
}

/// Zobrist 表（按棋盘尺寸缓存，单一 OnceLock，首次访问即建）
fn zobrist_tables(size: u8) -> &'static [u64] {
    static TABLES: OnceLock<HashMap<u8, Vec<u64>>> = OnceLock::new();
    let m = TABLES.get_or_init(|| {
        let mut m: HashMap<u8, Vec<u64>> = HashMap::new();
        for s in [9u8, 13, 19] {
            let n = s as usize * s as usize;
            let mut v = Vec::with_capacity(2 * n);
            let mut r = crate::engine::rng::Rng::new(0x9E37_79B9_7F4A_7C15 ^ (s as u64));
            for _ in 0..2 * n {
                v.push(r.next_u64());
            }
            m.insert(s, v);
        }
        m
    });
    m.get(&size)
        .unwrap_or_else(|| panic!("unsupported board size {size} (支持 9/13/19)"))
        .as_slice()
}

/// 4 邻接表（按尺寸缓存）：nbrs(size)[p] = [上,下,左,右]（越界为 PASS 哨兵）
fn neighbor_table(size: u8) -> &'static [[u16; 4]] {
    static NBR: OnceLock<HashMap<u8, Vec<[u16; 4]>>> = OnceLock::new();
    let m = NBR.get_or_init(|| {
        let mut all = HashMap::new();
        for s in [9u8, 13, 19] {
            let n = s as usize;
            let mut v = vec![[PASS; 4]; n * n];
            for y in 0..n {
                for x in 0..n {
                    let p = y * n + x;
                    v[p] = [
                        if y == 0 { PASS } else { ((y - 1) * n + x) as u16 },
                        if y + 1 == n { PASS } else { ((y + 1) * n + x) as u16 },
                        if x == 0 { PASS } else { (y * n + x - 1) as u16 },
                        if x + 1 == n { PASS } else { (y * n + x + 1) as u16 },
                    ];
                }
            }
            all.insert(s, v);
        }
        all
    });
    m.get(&size).expect("unsupported board size").as_slice()
}

#[derive(Clone)]
pub struct Board {
    size: u8,
    n: usize, // size*size
    stones: [u8; MAX_P],   // 0空 1黑 2白
    cid: [u16; MAX_P],     // 棋串编号，NO_CHAIN=空点
    next: [u16; MAX_P],    // 棋串环形链表
    chains: [Chain; MAX_CHAINS],
    n_chains: u16,
    hash: u64,
    cap_by: [u32; 2], // 黑方提子数 / 白方提子数
    // 气去重用的临时区（epoch 技法，避免每次清零）
    lib_mark: [u32; MAX_P],
    epoch: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoveInfo {
    pub captured: u16,           // 本手提子总数
    pub simple_ko: Option<u16>,  // 本手产生的简单劫点（对方立即回提即违规的点）
}

impl Board {
    pub fn new(size: u8) -> Board {
        assert!(size == 9 || size == 13 || size == 19, "仅支持 9/13/19 路棋盘");
        zobrist_tables(size); // 预热 + 尺寸校验
        let b = Board {
            size,
            n: size as usize * size as usize,
            stones: [0; MAX_P],
            cid: [NO_CHAIN; MAX_P],
            next: [0; MAX_P],
            chains: [Chain { color: 0, size: 0, head: 0, libs: 0 }; MAX_CHAINS],
            n_chains: 0,
            hash: 0,
            cap_by: [0, 0],
            lib_mark: [0; MAX_P],
            epoch: 0,
        };
        b
    }

    #[inline]
    pub fn size(&self) -> u8 { self.size }
    #[inline]
    pub fn points(&self) -> usize { self.n }
    #[inline]
    pub fn hash(&self) -> u64 { self.hash }
    /// 黑/白提子数（captured_by(Black) = 黑方吃掉的白子数）
    #[inline]
    pub fn captured_by(&self, c: Color) -> u32 { self.cap_by[c.player_idx()] }

    #[inline]
    pub fn color_at(&self, p: u16) -> Color {
        debug_assert!(p != PASS);
        Color::from_u8(self.stones[p as usize])
    }
    #[inline]
    pub fn is_empty(&self, p: u16) -> bool {
        p != PASS && self.stones[p as usize] == 0
    }

    #[inline]
    fn nbrs(&self, p: u16) -> [u16; 4] {
        neighbor_table(self.size)[p as usize]
    }

    /// 棋串的气数（p 上有子时）
    #[inline]
    pub fn chain_libs(&self, p: u16) -> u32 {
        let id = self.cid[p as usize];
        if id == NO_CHAIN { 0 } else { self.chains[id as usize].libs }
    }
    /// 棋串大小
    #[inline]
    pub fn chain_size(&self, p: u16) -> u16 {
        let id = self.cid[p as usize];
        if id == NO_CHAIN { 0 } else { self.chains[id as usize].size }
    }
    /// 枚举棋串所有棋子
    pub fn chain_stones(&self, p: u16, out: &mut Vec<u16>) {
        out.clear();
        let id = self.cid[p as usize];
        if id == NO_CHAIN { return; }
        let mut s = self.chains[id as usize].head;
        loop {
            out.push(s);
            s = self.next[s as usize];
            if s == self.chains[id as usize].head { break; }
        }
    }

    /// 精确 O(1) 自杀预检（docs §3 步骤 5）：
    /// 落子后己方串气为 0 ⟺ 四邻无空点 且 无“气≥2 的己方邻串” 且 无“气=1 的对方邻串”（可提）。
    pub fn is_suicide(&self, p: u16, c: Color) -> bool {
        debug_assert!(p != PASS);
        if self.stones[p as usize] != 0 { return false; } // 占据由调用方处理
        let my = c.to_u8();
        for q in self.nbrs(p) {
            if q == PASS { continue; }
            let s = self.stones[q as usize];
            if s == 0 { return false; }               // 有空邻点 → 必有气
            if s == my {
                if self.chains[self.cid[q as usize] as usize].libs >= 2 { return false; }
            } else if self.chains[self.cid[q as usize] as usize].libs == 1 {
                return false;                          // 可提对方 → 有气
            }
        }
        true
    }

    /// 空点快速合法性（占据 / 自杀 / 简单劫点），playout 高频路径使用。
    /// 注意：不检查超劫——playout 内按惯例仅用简单劫（Pachi 同款），正式落子由 Game 全检。
    #[inline]
    pub fn quick_legal(&self, p: u16, c: Color, ko_point: Option<u16>) -> bool {
        p != PASS
            && self.stones[p as usize] == 0
            && Some(p) != ko_point
            && !self.is_suicide(p, c)
    }

    /// 落子（提交，不回滚）。调用方必须保证 p 为空、非自杀（预检过）。
    /// 返回本手信息（提子数 / 新产生的简单劫点）。
    pub fn play(&mut self, p: u16, c: Color) -> MoveInfo {
        debug_assert!(p != PASS && self.stones[p as usize] == 0);
        let my = c.to_u8();

        // 1) 新建棋串
        let id_new = self.n_chains;
        self.n_chains += 1;
        debug_assert!((id_new as usize) < MAX_CHAINS, "chain arena overflow");
        self.chains[id_new as usize] = Chain { color: my, size: 1, head: p, libs: 0 };
        self.stones[p as usize] = my;
        self.cid[p as usize] = id_new;
        self.next[p as usize] = p;
        self.hash ^= zobrist_tables(self.size)[(my as usize - 1) * self.n + p as usize];

        // 2) 收集去重后的相邻己方/对方棋串
        let mut own = [0u16; 4]; let mut own_n = 0usize;
        let mut foe = [0u16; 4]; let mut foe_n = 0usize;
        for q in self.nbrs(p) {
            if q == PASS { continue; }
            let s = self.stones[q as usize];
            if s == 0 { continue; }
            let id = self.cid[q as usize];
            if s == my {
                if id != id_new && !own[..own_n].contains(&id) { own[own_n] = id; own_n += 1; }
            } else if !foe[..foe_n].contains(&id) {
                foe[foe_n] = id; foe_n += 1;
            }
        }

        // 3) 所有相邻对方串 -1 气；收集气为 0 者（规则：同时移除）
        let mut to_cap = [0u16; 4]; let mut cap_n = 0usize;
        for &e in &foe[..foe_n] {
            self.chains[e as usize].libs -= 1;
            if self.chains[e as usize].libs == 0 { to_cap[cap_n] = e; cap_n += 1; }
        }
        let mut captured: u16 = 0;
        for &e in &to_cap[..cap_n] {
            captured += self.remove_chain(e);
        }
        if captured > 0 {
            self.cap_by[(my as usize - 1)] += captured as u32;
        }

        // 4) 合并己方邻串（环形链表拼接 O(1)，成员 cid 改写 O(size)）
        for &o in &own[..own_n] {
            self.merge_into(id_new, o);
        }

        // 5) 精确重算新串的气（洪泛去重）
        self.chains[id_new as usize].libs = self.recount_libs(id_new);

        // 5b) Tromp-Taylor：自杀合法。若己方新串气为 0（无任何提子时才可能），
        //     该串立即消失，对方得子（RULES_ANALYSIS §4）。
        if self.chains[id_new as usize].libs == 0 {
            let n = self.remove_chain(id_new);
            self.cap_by[1 - (my as usize - 1)] += n as u32; // 对方提子计数
        }

        // 6) 简单劫点：恰好提 1 子、新串仅 1 子、仅剩 1 气 → 劫点=被提子位置
        let simple_ko = if captured == 1 {
            let ch = &self.chains[id_new as usize];
            if ch.size == 1 && ch.libs == 1 {
                // 那口气就是被提子的位置
                let mut ko = PASS;
                for q in self.nbrs(p) {
                    if q != PASS && self.stones[q as usize] == 0 { ko = q; break; }
                }
                Some(ko)
            } else { None }
        } else { None };

        MoveInfo { captured, simple_ko }
    }

    /// 移除整串（提子），返回移除的子数。给相邻棋串按“去重后的不同空点”还气。
    fn remove_chain(&mut self, e: u16) -> u16 {
        let head = self.chains[e as usize].head;
        let enemy_color = self.chains[e as usize].color;
        let mut cnt: u16 = 0;
        let mut s = head;
        loop {
            // 先记录后继（本点即将清空）
            let nx = self.next[s as usize];
            self.stones[s as usize] = 0;
            self.cid[s as usize] = NO_CHAIN;
            self.hash ^= zobrist_tables(self.size)[(enemy_color as usize - 1) * self.n + s as usize];
            // 还气：本点成为空点，是每个（不同于 e 的）相邻棋串的一口气
            let mut seen = [0u16; 4]; let mut seen_n = 0;
            for q in self.nbrs(s) {
                if q == PASS { continue; }
                let d = self.cid[q as usize];
                if d != NO_CHAIN && d != e && !seen[..seen_n].contains(&d) {
                    seen[seen_n] = d; seen_n += 1;
                    self.chains[d as usize].libs += 1;
                }
            }
            cnt += 1;
            if nx == head { break; }
            s = nx;
        }
        self.chains[e as usize].size = 0; // 标记竞技场槽位死亡
        cnt
    }

    /// 把串 o 并入串 m
    fn merge_into(&mut self, m: u16, o: u16) {
        let head_o = self.chains[o as usize].head;
        // 先遍历 o 的成员改写 cid（此时尚未拼接，o 环完整）
        let size_o = self.chains[o as usize].size;
        let mut s = head_o;
        for _ in 0..size_o {
            self.cid[s as usize] = m;
            s = self.next[s as usize];
        }
        // 拼接两个环
        let head_m = self.chains[m as usize].head;
        let t1 = self.next[head_m as usize];
        let t2 = self.next[head_o as usize];
        self.next[head_m as usize] = t2;
        self.next[head_o as usize] = t1;
        self.chains[m as usize].size += size_o;
        self.chains[o as usize].size = 0;
    }

    /// 洪泛精确统计棋串的气（epoch 去重）
    fn recount_libs(&mut self, id: u16) -> u32 {
        self.epoch += 1;
        let ep = self.epoch;
        let head = self.chains[id as usize].head;
        let size = self.chains[id as usize].size;
        let mut libs = 0u32;
        let mut s = head;
        for _ in 0..size {
            for q in self.nbrs(s) {
                if q != PASS && self.stones[q as usize] == 0 {
                    let qi = q as usize;
                    if self.lib_mark[qi] != ep {
                        self.lib_mark[qi] = ep;
                        libs += 1;
                    }
                }
            }
            s = self.next[s as usize];
        }
        libs
    }

    /// Tromp-Taylor/中国数子法的基础统计：黑地、白地（子+独占空），返回 (黑面积, 白面积)
    /// 空区归属：只邻黑→黑，只邻白→白，双方都邻→单官不计。
    pub fn area_count(&self) -> (i32, i32) {
        let mut b = 0i32;
        let mut w = 0i32;
        let mut seen = [false; MAX_P];
        for p in 0..self.n {
            match self.stones[p] {
                1 => b += 1,
                2 => w += 1,
                _ => {}
            }
            if self.stones[p] == 0 && !seen[p] {
                // 洪泛一个空区
                let mut touches_b = false;
                let mut touches_w = false;
                let mut region = 0i32;
                let mut stack = [0u16; MAX_P];
                let mut sp = 0usize;
                stack[sp] = p as u16; sp += 1;
                seen[p] = true;
                while sp > 0 {
                    sp -= 1;
                    let q = stack[sp] as usize;
                    region += 1;
                    for r in self.nbrs(q as u16) {
                        if r == PASS { continue; }
                        match self.stones[r as usize] {
                            0 => { if !seen[r as usize] { seen[r as usize] = true; stack[sp] = r; sp += 1; } }
                            1 => touches_b = true,
                            2 => touches_w = true,
                            _ => {}
                        }
                    }
                }
                if touches_b && !touches_w { b += region; }
                else if touches_w && !touches_b { w += region; }
            }
        }
        (b, w)
    }

    /// 目的 territories：黑围空、白围空（不含子本身，日式数目用），以及双活公共单官不计。
    pub fn territory_count(&self) -> (i32, i32) {
        let mut b = 0i32;
        let mut w = 0i32;
        let mut seen = [false; MAX_P];
        for p in 0..self.n {
            if self.stones[p] == 0 && !seen[p] {
                let mut touches_b = false;
                let mut touches_w = false;
                let mut region = 0i32;
                let mut stack = [0u16; MAX_P];
                let mut sp = 0usize;
                stack[sp] = p as u16; sp += 1;
                seen[p] = true;
                while sp > 0 {
                    sp -= 1;
                    let q = stack[sp] as usize;
                    region += 1;
                    for r in self.nbrs(q as u16) {
                        if r == PASS { continue; }
                        match self.stones[r as usize] {
                            0 => { if !seen[r as usize] { seen[r as usize] = true; stack[sp] = r; sp += 1; } }
                            1 => touches_b = true,
                            2 => touches_w = true,
                            _ => {}
                        }
                    }
                }
                if touches_b && !touches_w { b += region; }
                else if touches_w && !touches_b { w += region; }
            }
        }
        (b, w)
    }

    /// 盘上棋子总数
    pub fn stone_count(&self) -> usize {
        self.stones[..self.n].iter().filter(|&&s| s != 0).count()
    }

    /// 盘面快照（含空=0/黑=1/白=2），供 playout 统计与 UI 导出
    pub fn stone_snapshot(&self) -> [u8; MAX_P] {
        self.stones
    }

    /// 内部接口：直接清空一个点（终局死子删除用，仅限克隆盘计分场景；
    /// 不维护气/哈希一致性，不用于对弈路径）。
    pub fn debug_clear_stone(&mut self, p: u16) {
        debug_assert!(p != PASS && (p as usize) < MAX_P);
        self.stones[p as usize] = 0;
        self.cid[p as usize] = NO_CHAIN;
        self.next[p as usize] = p;
    }

    /// 供计分/死子标记 UI 使用：p 所属棋串的全部成员
    pub fn chain_group(&self, p: u16) -> Vec<u16> {
        let mut v = Vec::new();
        self.chain_stones(p, &mut v);
        v
    }

    /// 真眼判定（playout 过滤器）：p 为 c 的真眼 ⟺ 四邻全为 c（或边界），
    /// 且对角线上敌方子数量满足：内部 ≤1、边/角 =0（MoGo 标准近似）。
    pub fn is_true_eye(&self, p: u16, c: Color) -> bool {
        let my = c.to_u8();
        let mut diag_foe = 0i32;
        let mut diag_total = 0i32;
        for r in self.nbrs(p) {
            if r == PASS { continue; }
            let s = self.stones[r as usize];
            if s != my { return false; } // 有空/敌邻点 → 非真眼
        }
        let n = self.size as i32;
        let x = p as i32 % n;
        let y = p as i32 / n;
        for (dx, dy) in [(-1, -1), (1, -1), (-1, 1), (1, 1)] {
            let xx = x + dx;
            let yy = y + dy;
            if xx < 0 || yy < 0 || xx >= n || yy >= n { continue; }
            diag_total += 1;
            let s = self.stones[(yy * n + xx) as usize];
            if s != 0 && s != my { diag_foe += 1; }
        }
        let on_edge = x == 0 || y == 0 || x == n - 1 || y == n - 1;
        if on_edge { diag_foe == 0 } else { diag_foe <= 1 && diag_total > 0 }
    }

    // ---------- 坐标 ----------
    /// 线性索引 → "Q16"（字母跳过 I；行号 1=底行）
    pub fn coord(&self, p: u16) -> String {
        if p == PASS { return "pass".into(); }
        let n = self.size as usize;
        let x = p as usize % n;
        let y = p as usize / n;
        let letters = b"ABCDEFGHJKLMNOPQRST";
        let row = n - y; // y=0 是顶行 = 第 n 行
        format!("{}{}", letters[x] as char, row)
    }
    pub fn parse_coord(size: u8, s: &str) -> Option<u16> {
        let s = s.trim();
        if s.eq_ignore_ascii_case("pass") { return Some(PASS); }
        let s = s.replace(['(', ')'], "");
        let mut it = s.chars();
        let col = it.next()?.to_ascii_uppercase();
        let row: usize = it.as_str().trim().parse().ok()?;
        let letters = b"ABCDEFGHJKLMNOPQRST";
        let x = letters.iter().position(|&c| c == col as u8)?;
        if x >= size as usize || row == 0 || row > size as usize { return None; }
        let y = size as usize - row;
        Some((y * size as usize + x) as u16)
    }

    /// 所有空点
    pub fn empties(&self) -> Vec<u16> {
        let mut v = Vec::with_capacity(self.n);
        for p in 0..self.n {
            if self.stones[p] == 0 { v.push(p as u16); }
        }
        v
    }

    /// 供调试/测试：串数据完整性校验（每个活串的气数与洪泛实测一致、链表完整）
    pub fn check_integrity(&self) -> Result<(), &'static str> {
        for p in 0..self.n {
            let s = self.stones[p];
            let id = self.cid[p];
            if s == 0 {
                if id != NO_CHAIN { return Err("empty point has chain id"); }
                continue;
            }
            if id == NO_CHAIN { return Err("stone without chain"); }
            if self.chains[id as usize].color != s { return Err("chain color mismatch"); }
        }
        // 每个活串：重算气对比
        let mut checked = [false; MAX_CHAINS];
        for p in 0..self.n {
            let id = self.cid[p];
            if id == NO_CHAIN || checked[id as usize] { continue; }
            checked[id as usize] = true;
            let ch = self.chains[id as usize];
            // 走链表数 size
            let mut cnt = 0u16;
            let mut s = ch.head;
            loop {
                cnt += 1;
                if cnt > ch.size { return Err("chain ring broken (loop > size)"); }
                if self.cid[s as usize] != id { return Err("ring contains foreign stone"); }
                s = self.next[s as usize];
                if s == ch.head { break; }
            }
            if cnt != ch.size { return Err("chain size mismatch"); }
            // 洪泛气
            let mut libs = 0u32;
            let mut mark = [false; MAX_P];
            let mut s = ch.head;
            loop {
                for q in self.nbrs(s) {
                    if q != PASS && self.stones[q as usize] == 0 && !mark[q as usize] {
                        mark[q as usize] = true;
                        libs += 1;
                    }
                }
                s = self.next[s as usize];
                if s == ch.head { break; }
            }
            if libs != ch.libs { return Err("chain lib count mismatch"); }
        }
        // 哈希重算对比
        let mut h = 0u64;
        for p in 0..self.n {
            if self.stones[p] != 0 {
                h ^= zobrist_tables(self.size)[(self.stones[p] as usize - 1) * self.n + p];
            }
        }
        if h != self.hash { return Err("zobrist hash mismatch"); }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b19() -> Board { Board::new(19) }
    fn p(size: u8, s: &str) -> u16 { Board::parse_coord(size, s).unwrap() }

    #[test]
    fn coord_roundtrip() {
        let b = b19();
        for q in 0..361u16 {
            let c = b.coord(q);
            assert_eq!(Board::parse_coord(19, &c), Some(q), "{c}");
        }
        assert_eq!(b.coord(p(19, "D4")), "D4");
        assert_eq!(b.coord(p(19, "Q16")), "Q16");
        assert_eq!(b.coord(p(19, "K10")), "K10");
        assert_eq!(b.coord(PASS), "pass");
    }

    #[test]
    fn single_stone_liberties() {
        let mut b = b19();
        let info = b.play(p(19, "K10"), Color::Black);
        assert_eq!(info.captured, 0);
        assert_eq!(info.simple_ko, None);
        assert_eq!(b.chain_libs(p(19, "K10")), 4);
        assert_eq!(b.chain_size(p(19, "K10")), 1);
        b.check_integrity().unwrap();
    }

    #[test]
    fn chain_merge_and_libs() {
        let mut b = b19();
        let k = |s: &str| p(19, s);
        b.play(k("K10"), Color::Black);
        b.play(k("K11"), Color::Black);
        assert_eq!(b.chain_size(k("K10")), 2);
        assert_eq!(b.chain_libs(k("K10")), 6);
        b.play(k("J10"), Color::Black);
        b.play(k("L10"), Color::Black);
        b.check_integrity().unwrap();
        assert_eq!(b.chain_size(k("K10")), 4);
        assert_eq!(b.chain_libs(k("K10")), 8);
        b.play(k("D4"), Color::White);
        assert_eq!(b.chain_libs(k("K10")), 8);
        assert_eq!(b.chain_libs(k("D4")), 4);
        b.check_integrity().unwrap();
    }

    #[test]
    fn capture_single_and_counts() {
        let mut b = b19();
        let k = |s: &str| p(19, s);
        b.play(k("K10"), Color::White);
        b.play(k("J10"), Color::Black);
        b.play(k("K9"), Color::Black);
        b.play(k("L10"), Color::Black);
        assert_eq!(b.chain_libs(k("K10")), 1);
        let info = b.play(k("K11"), Color::Black);
        assert_eq!(info.captured, 1);
        assert!(b.is_empty(k("K10")));
        assert_eq!(b.captured_by(Color::Black), 1);
        assert_eq!(b.captured_by(Color::White), 0);
        b.check_integrity().unwrap();
    }

    #[test]
    fn capture_restores_liberties() {
        let mut b = b19();
        let k = |s: &str| p(19, s);
        b.play(k("C19"), Color::White);
        b.play(k("B19"), Color::Black);
        b.play(k("C18"), Color::Black);
        assert_eq!(b.chain_libs(k("C19")), 1);
        let info = b.play(k("D19"), Color::Black);
        assert_eq!(info.captured, 1);
        assert!(b.is_empty(k("C19")));
        // B19 与 C18/D19 均为对角/隔位关系（各自独立串）：
        // B19 气 = A19, B18, C19 = 3；C18 气 = B18, D18, C17, C19 = 4；D19 气 = C19, E19, D18 = 3
        assert_eq!(b.chain_libs(k("B19")), 3);
        assert_eq!(b.chain_libs(k("C18")), 4);
        assert_eq!(b.chain_libs(k("D19")), 3);
        b.check_integrity().unwrap();
    }

    #[test]
    fn simple_ko_point_detected() {
        // 标准单劫形：黑 E5 被白三面包围（E6/E4/F5），仅剩 D5 一气；
        // 劫点 D5 的其余邻点（C5/D4/D6）全为黑 —— 白 D5 提子后成孤子 1 气。
        let mut b = b19();
        let k = |s: &str| p(19, s);
        b.play(k("E5"), Color::Black);
        b.play(k("E6"), Color::White);
        b.play(k("D6"), Color::Black);
        b.play(k("E4"), Color::White);
        b.play(k("D4"), Color::Black);
        b.play(k("F5"), Color::White);
        b.play(k("C5"), Color::Black);
        assert_eq!(b.chain_libs(k("E5")), 1);
        let info = b.play(k("D5"), Color::White);
        assert_eq!(info.captured, 1);
        assert!(b.is_empty(k("E5")));
        assert_eq!(info.simple_ko, Some(k("E5")));
        let info2 = b.play(k("E5"), Color::Black);
        assert_eq!(info2.captured, 1);
        assert_eq!(info2.simple_ko, Some(k("D5")));
        b.check_integrity().unwrap();
    }

    #[test]
    fn suicide_detection() {
        let mut b = b19();
        let k = |s: &str| p(19, s);
        for s in ["C4", "E4", "D3", "D5"] { b.play(k(s), Color::White); }
        assert!(b.is_suicide(k("D4"), Color::Black));
        assert!(!b.is_suicide(k("D4"), Color::White));
        // "敌方 1 气串可提" → 预检必须判非自杀（倒扑场景，见 snapback_order）
        let mut b2 = Board::new(9);
        let k9 = |s: &str| Board::parse_coord(9, s).unwrap();
        b2.play(k9("A2"), Color::White);
        b2.play(k9("B1"), Color::White);
        b2.play(k9("A3"), Color::Black);
        b2.play(k9("B2"), Color::Black);
        b2.play(k9("C1"), Color::Black);
        assert!(!b2.is_suicide(k9("A1"), Color::Black));
    }

    #[test]
    fn multi_capture_simultaneous() {
        // 一手双提：白 B5、D5 都只剩 C5 一气，黑 C5 同时提两串
        let mut b = Board::new(9);
        let k = |s: &str| Board::parse_coord(9, s).unwrap();
        for s in ["B5", "D5"] { b.play(k(s), Color::White); }
        for s in ["C6", "C4", "B6", "B4", "D6", "D4", "A5", "E5"] { b.play(k(s), Color::Black); }
        assert_eq!(b.chain_libs(k("B5")), 1);
        assert_eq!(b.chain_libs(k("D5")), 1);
        let info = b.play(k("C5"), Color::Black);
        assert_eq!(info.captured, 2);
        assert!(b.is_empty(k("B5")) && b.is_empty(k("D5")));
        assert_eq!(b.captured_by(Color::Black), 2);
        b.check_integrity().unwrap();
    }

    #[test]
    fn snapback_order() {
        // 角部倒扑：白 A2、白 B1 为两个互不相连的串，各剩 A1 一口气。
        // A1 四邻全白 —— "无提子视角"下是死点；但黑下 A1 同时提走两串 → 合法。
        // 对应 docs/RULES_ANALYSIS.md §3：先提对方、再判自杀。
        let mut b = Board::new(9);
        let k = |s: &str| Board::parse_coord(9, s).unwrap();
        b.play(k("A2"), Color::White);
        b.play(k("B1"), Color::White);
        b.play(k("A3"), Color::Black);
        b.play(k("B2"), Color::Black);
        b.play(k("C1"), Color::Black);
        assert_eq!(b.chain_libs(k("A2")), 1);
        assert_eq!(b.chain_libs(k("B1")), 1);
        assert!(!b.is_suicide(k("A1"), Color::Black));
        let info = b.play(k("A1"), Color::Black);
        assert_eq!(info.captured, 2);
        assert!(b.is_empty(k("A2")) && b.is_empty(k("B1")));
        assert_eq!(b.chain_libs(k("A1")), 2);
        b.check_integrity().unwrap();
    }

    #[test]
    fn area_count_basic() {
        let mut b = Board::new(9);
        for x in 0..9 { b.play((8 * 9 + x) as u16, Color::Black); }
        let (bs, ws) = b.area_count();
        assert_eq!(bs, 81);
        assert_eq!(ws, 0);
        let (tb, tw) = b.territory_count();
        assert_eq!(tb, 72);
        assert_eq!(tw, 0);
    }

    #[test]
    fn true_eye_detection() {
        let mut b = Board::new(9);
        let k = |s: &str| Board::parse_coord(9, s).unwrap();
        for s in ["A5", "C5", "B4", "B6"] { b.play(k(s), Color::Black); }
        assert!(b.is_true_eye(k("B5"), Color::Black));
        assert!(!b.is_true_eye(k("B5"), Color::White));
        let mut b2 = Board::new(9);
        b2.play(k("A2"), Color::Black);
        b2.play(k("B1"), Color::Black);
        assert!(b2.is_true_eye(k("A1"), Color::Black));
        b2.play(k("B2"), Color::White);
        assert!(!b2.is_true_eye(k("A1"), Color::Black));
    }

    #[test]
    fn zobrist_and_undo_consistency_fuzz() {
        let mut rng = crate::engine::rng::Rng::new(12345);
        for _ in 0..30 {
            let mut b = Board::new(9);
            let mut to_move = Color::Black;
            for _ in 0..400 {
                let empt = b.empties();
                if empt.is_empty() { break; }
                let cand = empt[rng.below(empt.len() as u32) as usize];
                if b.is_suicide(cand, to_move) { to_move = to_move.opposite(); continue; }
                b.play(cand, to_move);
                to_move = to_move.opposite();
                if rng.below(16) == 0 {
                    b.check_integrity().unwrap();
                }
            }
            b.check_integrity().unwrap();
        }
    }
}
