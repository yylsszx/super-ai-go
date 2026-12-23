//! 纯 Rust gzip（RFC 1952）/ DEFLATE（RFC 1951）解压器。
//! KataGo .bin.gz 与通用用途；无第三方依赖。

pub fn gunzip(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.len() < 18 || data[0] != 0x1f || data[1] != 0x8b {
        return Err("不是 gzip 流（magic 不符）".into());
    }
    if data[2] != 8 {
        return Err(format!("不支持的压缩方法 {}", data[2]));
    }
    let flg = data[3];
    let mut pos = 10usize;
    // FEXTRA
    if flg & 0x04 != 0 {
        if pos + 2 > data.len() { return Err("gzip 头损坏（FEXTRA）".into()); }
        let xlen = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
        pos += 2 + xlen;
    }
    // FNAME
    if flg & 0x08 != 0 {
        while pos < data.len() && data[pos] != 0 { pos += 1; }
        pos += 1;
    }
    // FCOMMENT
    if flg & 0x10 != 0 {
        while pos < data.len() && data[pos] != 0 { pos += 1; }
        pos += 1;
    }
    // FHCRC
    if flg & 0x02 != 0 {
        pos += 2;
    }
    if pos >= data.len() { return Err("gzip 头后无数据".into()); }
    inflate(&data[pos..])
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,   // 字节位置
    bit: u32,     // 当前字节内位位置
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self { BitReader { data, pos: 0, bit: 0 } }
    #[inline]
    fn read_bit(&mut self) -> Result<u32, String> {
        if self.pos >= self.data.len() { return Err("DEFLATE 流意外结束".into()); }
        let v = (self.data[self.pos] >> self.bit) & 1;
        self.bit += 1;
        if self.bit == 8 { self.bit = 0; self.pos += 1; }
        Ok(v as u32)
    }
    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        let mut v = 0u32;
        for i in 0..n {
            v |= self.read_bit()? << i;
        }
        Ok(v)
    }
    fn align_byte(&mut self) {
        if self.bit != 0 { self.bit = 0; self.pos += 1; }
    }
}

/// 简单 Huffman 解码表
struct Huffman {
    // canonical Huffman: 每个符号的 (code_len)；构造解码用逐位行走
    counts: [u16; 16],   // 各长度的码字数
    symbols: Vec<u16>,   // 按长度排序的符号
}

impl Huffman {
    fn new(lengths: &[u8]) -> Huffman {
        let mut counts = [0u16; 16];
        for &l in lengths {
            counts[l as usize] += 1;
        }
        counts[0] = 0;
        let mut offs = [0u16; 16];
        for i in 1..16 {
            offs[i] = offs[i - 1] + counts[i - 1];
        }
        let mut symbols = vec![0u16; lengths.len()];
        for (sym, &l) in lengths.iter().enumerate() {
            if l != 0 {
                symbols[offs[l as usize] as usize] = sym as u16;
                offs[l as usize] += 1;
            }
        }
        Huffman { counts, symbols }
    }

    fn decode(&self, br: &mut BitReader) -> Result<u16, String> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for len in 1..16 {
            code |= br.read_bit()? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err("Huffman 解码失败（码表损坏）".into())
    }
}

const LEN_BASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

pub fn inflate(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut br = BitReader::new(data);
    let mut out: Vec<u8> = Vec::with_capacity(data.len() * 4);
    loop {
        let bfinal = br.read_bit()?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                // 无压缩块
                br.align_byte();
                if br.pos + 4 > br.data.len() { return Err("stored 块头损坏".into()); }
                let len = u16::from_le_bytes([br.data[br.pos], br.data[br.pos + 1]]) as usize;
                br.pos += 4;
                if br.pos + len > br.data.len() { return Err("stored 块数据不足".into()); }
                out.extend_from_slice(&br.data[br.pos..br.pos + len]);
                br.pos += len;
            }
            1 => {
                // 固定 Huffman
                let mut lit_lengths = [0u8; 288];
                for (i, l) in lit_lengths.iter_mut().enumerate() {
                    *l = match i {
                        0..=143 => 8,
                        144..=255 => 9,
                        256..=279 => 7,
                        _ => 8,
                    };
                }
                let dist_lengths = [5u8; 30];
                let lit_h = Huffman::new(&lit_lengths);
                let dist_h = Huffman::new(&dist_lengths);
                inflate_block(&mut br, &mut out, &lit_h, &dist_h)?;
            }
            2 => {
                // 动态 Huffman
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                let mut clen = [0u8; 19];
                for i in 0..hclen {
                    clen[ORDER[i]] = br.read_bits(3)? as u8;
                }
                let clen_h = Huffman::new(&clen);
                let mut lengths = vec![0u8; hlit + hdist];
                let mut i = 0;
                while i < hlit + hdist {
                    let sym = clen_h.decode(&mut br)?;
                    match sym {
                        0..=15 => {
                            lengths[i] = sym as u8;
                            i += 1;
                        }
                        16 => {
                            if i == 0 { return Err("重复码长无前驱".into()); }
                            let prev = lengths[i - 1];
                            let rep = 3 + br.read_bits(2)? as usize;
                            for _ in 0..rep {
                                if i >= lengths.len() { return Err("CL 重复越界".into()); }
                                lengths[i] = prev;
                                i += 1;
                            }
                        }
                        17 => {
                            let rep = 3 + br.read_bits(3)? as usize;
                            i += rep;
                        }
                        18 => {
                            let rep = 11 + br.read_bits(7)? as usize;
                            i += rep;
                        }
                        _ => return Err("CL 符号非法".into()),
                    }
                }
                if i > hlit + hdist { return Err("CL 长度越界".into()); }
                let lit_h = Huffman::new(&lengths[..hlit]);
                let dist_h = Huffman::new(&lengths[hlit..]);
                inflate_block(&mut br, &mut out, &lit_h, &dist_h)?;
            }
            _ => return Err("非法 BTYPE".into()),
        }
        if bfinal == 1 { break; }
    }
    Ok(out)
}

fn inflate_block(br: &mut BitReader, out: &mut Vec<u8>, lit_h: &Huffman, dist_h: &Huffman) -> Result<(), String> {
    loop {
        let sym = lit_h.decode(br)?;
        if sym < 256 {
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            let li = (sym - 257) as usize;
            if li >= 29 { return Err("长度符号非法".into()); }
            let len = LEN_BASE[li] as usize + br.read_bits(LEN_EXTRA[li] as u32)? as usize;
            let dsym = dist_h.decode(br)? as usize;
            if dsym >= 30 { return Err("距离符号非法".into()); }
            let dist = DIST_BASE[dsym] as usize + br.read_bits(DIST_EXTRA[dsym] as u32)? as usize;
            if dist > out.len() { return Err("距离超出历史窗口".into()); }
            let start = out.len() - dist;
            for k in 0..len {
                let b = out[start + k];
                out.push(b);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gunzip_roundtrip() {
        // 用 gzip 压缩一段已知数据再解压
        let original = b"hello super-ai-go, kata-go model weights, 0123456789".repeat(50);
        let gz_path = "/tmp/test_inflate.gz";
        std::process::Command::new("gzip")
            .args(["-c", "-9"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .map(|mut ch| {
                use std::io::Write;
                {
                    let mut stdin = ch.stdin.take().unwrap();
                    stdin.write_all(&original).ok();
                } // stdin 在 wait 前丢弃，避免死锁
                let out = ch.wait_with_output().unwrap();
                std::fs::write(gz_path, &out.stdout).unwrap();
            });
        let gz = std::fs::read(gz_path).unwrap();
        let dec = gunzip(&gz).unwrap();
        assert_eq!(dec, original);
        assert!(gz.len() < original.len() / 4, "压缩应有效: {} vs {}", gz.len(), original.len());
    }
}
