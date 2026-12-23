//! policy_check：检查学生网络政策集中度是否接近教师
use go_engine::engine::board::{Board, Color};
use go_engine::engine::nn::NeuralNet;

fn main() {
    let path = std::env::args().nth(1).unwrap_or("web/model9-distilled.bin".into());
    let data = std::fs::read(&path).expect("读权重");
    let mut net = NeuralNet::load_bytes(&data).expect("解析");
    println!("网络：{}", net.save_prelude());
    let b = Board::new(9);
    let pv = net.eval_position(&b, Color::Black, None);
    let mut pr = pv.priors.clone();
    pr.sort_by(|a, c| c.1.partial_cmp(&a.1).unwrap());
    let top5: f32 = pr.iter().take(5).map(|x| x.1).sum();
    let top1 = pr[0].1;
    let vstr = match pv.value_black { Some(v) => format!("{v:.3}"), None => "混合模式(playout估值)".into() };
    println!("空盘9路 top1={:.1}% top5={:.1}% 价值={}", top1 * 100.0, top5 * 100.0, vstr);
    for (i, &(mv, p)) in pr.iter().take(6).enumerate() {
        println!("  #{} {} {:.1}%", i + 1, b.coord(mv), p * 100.0);
    }
    println!("（教师参考：top5 集中度 70%+；均匀随机 top5≈6%）");
}
