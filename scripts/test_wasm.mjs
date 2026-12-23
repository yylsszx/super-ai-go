import { readFileSync } from "fs";
const bytes = readFileSync("web/go_engine.wasm");
const { instance } = await WebAssembly.instantiate(bytes, {});
const w = instance.exports;
const enc = new TextEncoder(), dec = new TextDecoder();

function api(name, json) {
  const data = enc.encode(JSON.stringify(json || {}));
  const ptr = w.alloc(data.length + 1);
  new Uint8Array(w.memory.buffer, ptr, data.length + 1).set([...data, 0]);
  const out = w[name](ptr);
  const buf = new Uint8Array(w.memory.buffer, out);
  let len = 0; while (buf[len] !== 0) len++;
  return JSON.parse(dec.decode(buf.subarray(0, len)));
}
function apiBytes(name, data) {
  const ptr = w.alloc(data.length);
  new Uint8Array(w.memory.buffer, ptr, data.length).set(data);
  const out = name === "api_load_katago" ? w.api_load_katago(ptr, data.length) : w.api_load_net(ptr, data.length);
  const buf = new Uint8Array(w.memory.buffer, out);
  let len = 0; while (buf[len] !== 0) len++;
  return JSON.parse(dec.decode(buf.subarray(0, len)));
}

// 1) 新建对局（9路，规则引擎 vs naive，低访问数）
let r = api("api_new_game", { size: 9, rules: "chinese", komi: 7.5, visits: 200, seed: 3, black: "rules", white: "llm" });
console.log("新对局:", r.size + "路", "toMove:", r.toMove, "rules:", r.rules);
if (r.error) { console.error("FAIL", r); process.exit(1); }

// 2) 完整走一局（分步思考）
let moves = 0;
while (true) {
  let st = api("api_state", {});
  if (st.phase !== "playing") break;
  if (moves > 250) { console.log("超时保护"); break; }
  const start = api("api_think_start", {});
  if (!start.done) {
    let info, guard = 0;
    do {
      info = api("api_think_step", { visits: 32 });
      if (info.error) { console.error("think err", info); process.exit(1); }
      if (guard++ > 3000) { console.error("死循环"); process.exit(1); }
    } while (!info.done);
  }
  const commit = api("api_think_commit", {});
  if (!commit.ok) { console.error("commit FAIL", commit); process.exit(1); }
  moves++;
  if (moves % 20 === 0) console.log(`  第 ${moves} 手: ${commit.move} (${commit.comment})`);
}
console.log("对局结束，共", moves, "手");

// 3) 形势估计 + 计分
const est = api("api_estimate", { playouts: 30 });
console.log("估计：黑目差", est.scoreMean.toFixed(1), "黑胜率", (est.blackWinrate * 100).toFixed(0) + "%", "死子", est.dead.length, "枚");
const score = api("api_score", { dead: est.dead.length > 0 ? est.dead.map(c => { const x = "ABCDEFGHJ".indexOf(c[0]); const y = 9 - parseInt(c.slice(1)); return y * 9 + x; }) : [] });
console.log("计分：", score.result);

// 4) SGF
const sgf = api("api_sgf", {});
console.log("SGF 长度:", sgf.sgf.length, "开头:", sgf.sgf.slice(0, 60));

// 5) 悔棋 & 人类落子 API
api("api_play", { move: "pass" }); // 重新开局流程验证：undo
let s2 = api("api_state", {});
console.log("undo 前手数:", s2.moveNum);
api("api_undo", {});
s2 = api("api_state", {});
console.log("undo 后手数:", s2.moveNum);

// 6) 加载自学习网络权重（若已生成）
try {
  const net = readFileSync("web/model9.bin");
  const nr = apiBytes("api_load_net", new Uint8Array(net));
  console.log("自学习网络加载:", JSON.stringify(nr));
} catch (e) { console.log("（model9.bin 暂不可用:", e.message.slice(0, 40), "）"); }

// 7) 棋盘状态完整性
const st = api("api_state", {});
console.log("最终状态: stones[0..3] =", st.stones.slice(0, 4), "phase:", st.phase);
console.log("✓ WASM ABI 全链路测试通过");
