//! b10c128 文本格式网络验证（/tmp/kata_b10c128.txt.gz）
use go_engine::engine::board::{Board, Color};
use go_engine::engine::katago::{encode_katago_features, GameContext, KataGoModel};
use go_engine::engine::rules::Rules;

#[test]
#[ignore]
fn b10c128_load_and_eval() {
    let t0 = std::time::Instant::now();
    let mut model = KataGoModel::load_file("/tmp/kata_b10c128.txt.gz").expect("加载失败");
    println!("加载耗时 {:.1}s：{} v{} trunkC={} 参数 {:.1}M（文本格式）",
        t0.elapsed().as_secs_f32(), model.name, model.version, model.trunk_c, model.param_count() as f64 / 1e6);
    assert_eq!(model.trunk_c, 128);
    assert!(model.version >= 7 && model.version <= 11, "kata1 早期网络应为 v8/v11：{}", model.version);

    let rules = Rules::chinese(19);
    let ctx = GameContext::new(rules);
    let feats = encode_katago_features(&ctx, Color::Black, None, 0);
    let t1 = std::time::Instant::now();
    let (logits, pla_win, score) = model.raw_eval(&feats.spatial, &feats.global_feat, None, 19);
    let dt = t1.elapsed().as_secs_f32();
    println!("单次前向耗时 {dt:.2}s：行棋方胜率 {pla_win:.3} 目差 {score:.1}");
    let np = 19 * 19;
    let mut ranked: Vec<(usize, f32)> = logits[..np].iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let b = Board::new(19);
    let top: Vec<String> = ranked.iter().take(6).map(|&(p, l)| format!("{}({:.2})", b.coord(p as u16), l)).collect();
    println!("空盘策略 top6: {}", top.join(" "));
    assert!(pla_win > 0.30 && pla_win < 0.70);
    let (bp, _) = ranked[0];
    let x = bp % 19; let y = bp / 19;
    assert!(x.min(18 - x).min(y.min(18 - y)) >= 2, "最佳着不应在一二线");
}
