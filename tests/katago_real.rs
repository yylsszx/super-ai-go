//! 真实 KataGo 人类SL模型端到端验证（模型文件 /tmp/humanv0.bin.gz，99MB，不入仓库）
use go_engine::engine::board::{Board, Color};
use go_engine::engine::katago::{encode_katago_features, encode_metadata, GameContext, KataGoModel, KataGoPolicy};
use go_engine::engine::mcts::PolicySource;
use go_engine::engine::rules::Rules;

#[test]
#[ignore]
fn human_v0_end_to_end() {
    let mut model = KataGoModel::load_file("/tmp/humanv0.bin.gz").expect("加载失败");
    println!("模型: {} v{} trunkC={} 参数 {:.1}M meta_enc={}",
        model.name, model.version, model.trunk_c, model.param_count() as f64 / 1e6, model.meta_encoder_version);
    assert_eq!(model.version, 15);
    assert_eq!(model.trunk_c, 384);
    assert_eq!(model.num_input_spatial, 22);
    assert_eq!(model.num_input_global, 19);
    assert_eq!(model.meta_encoder_version, 1);
    assert!((model.post_score_mean - 20.0).abs() < 1e-3);
    assert!((model.post_st_score_error - 150.0).abs() < 1e-3);
    let pc = model.param_count();
    assert!(pc > 25_000_000 && pc < 32_000_000, "参数量异常: {pc}");

    let rules = Rules::chinese(19);
    let ctx = GameContext::new(rules);
    let feats = encode_katago_features(&ctx, Color::Black, None, 0);
    let meta = encode_metadata("rank_9d", 19 * 19, 1_700_000_000).unwrap();
    let (logits, pla_win, pla_score) = model.raw_eval(&feats.spatial, &feats.global_feat, Some(&meta), 19);
    println!("空盘 rank_9d：黑胜率={pla_win:.3} 目差={pla_score:.1}");
    let np = 19 * 19;
    let mut ranked: Vec<(usize, f32)> = logits[..np].iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let b = Board::new(19);
    let top: Vec<String> = ranked.iter().take(8).map(|&(p, l)| format!("{}({:.2})", b.coord(p as u16), l)).collect();
    println!("策略 top8: {}", top.join(" "));
    assert!(pla_win > 0.30 && pla_win < 0.70, "空盘胜率异常: {pla_win}");
    let &(best_p, _) = ranked.first().unwrap();
    let x = best_p % 19;
    let y = best_p / 19;
    let edge = x.min(18 - x).min(y.min(18 - y));
    assert!(edge >= 2, "最佳着法不应在一二线: {} (edge={edge})", b.coord(best_p as u16));
}

#[test]
#[ignore]
fn human_v0_policy_bridge() {
    let mut model = KataGoModel::load_file("/tmp/humanv0.bin.gz").unwrap();
    let rules = Rules::chinese(19);
    let ctx = GameContext::new(rules);
    let mut pol = KataGoPolicy::new(model, ctx, "rank_3d");
    let b = Board::new(19);
    let pv = pol.evaluate(&b, Color::Black, None).unwrap();
    let sum: f32 = pv.priors.iter().map(|&(_, p)| p).sum();
    assert!((sum - 1.0).abs() < 1e-3);
    let mut pr = pv.priors.clone();
    pr.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let top5: f32 = pr.iter().take(5).map(|x| x.1).sum();
    println!("top5 先验占比: {:.1}% 黑胜率: {:.3}", top5 * 100.0, pv.value_black);
    assert!(top5 > 0.10, "职业开局应集中: {top5}");
}
