use go_engine::engine::inflate::gunzip;

#[test]
fn check_real_gzip() {
    let data = std::fs::read("/tmp/humanv0.bin.gz").unwrap();
    let raw = gunzip(&data).unwrap();
    println!("解压长度: {}（gzip 头声明 107185997）", raw.len());
    assert_eq!(raw.len(), 107185997, "解压长度不符 → inflate 有 bug");
    println!("前 200 字节:\n{}", String::from_utf8_lossy(&raw[..200]));
    // 逐 token 打印前 40 个
    let mut pos = 0usize;
    let mut n = 0;
    while pos < raw.len() && n < 90 {
        while pos < raw.len() && matches!(raw[pos], b' ' | b'\t' | b'\r' | b'\n' | 0x0b | 0x0c) { pos += 1; }
        let start = pos;
        while pos < raw.len() && !matches!(raw[pos], b' ' | b'\t' | b'\r' | b'\n' | 0x0b | 0x0c) { pos += 1; }
        if pos == start { break; }
        let tok = &raw[start..pos];
        if std::str::from_utf8(tok).is_ok() {
            println!("  token[{}] = {:?} @{}", n, String::from_utf8_lossy(tok), start);
        } else {
            println!("  token[{}] = <二进制 {} 字节> @{}", n, pos - start, start);
        }
        n += 1;
    }
}
