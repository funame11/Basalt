//! 計測値。Prometheus のテキスト形式で返す。

use crate::worker::stop_name;
use basalt_core::Result;
use basalt_engine::{Backend, Stats};
use basalt_plan::Place;
use basalt_sched::pressure::Level;
use basalt_sched::{Counters, Runtime, Stop, Summary};
use std::collections::VecDeque;
use std::fmt::Write;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// ある時点の、推論の状態。
#[derive(Debug, Clone, Copy, Default)]
pub struct Snapshot {
    pub stats: Stats,
    pub counters: Counters,
    pub active: usize,
    pub waiting: usize,
    pub level: Level,
    /// 使用中のブロックと全体。グローバル、ローカルの順。
    pub kv: [(usize, usize); 2],
    pub pcie_peak: f64,
    pub rho: f64,
    /// Tier 0〜3 が使う VRAM のバイト数。
    pub tiers: [u64; 4],
    /// FFN の層の数。常駐、転送、RAM 側の順。
    pub layers: [u32; 3],
}

impl Snapshot {
    pub fn of(r: &Runtime) -> Result<Self> {
        let p = &r.prepared.plan;
        let v = &p.vram;
        let l = r.engine.limits();
        let used = r.sched.kv_used();
        // 担当は実行中に変わる
        let places = r.sched.tuner.as_ref().map(|t| t.places());
        let places = places.unwrap_or_else(|| p.layers.clone());
        let count = |x| places.iter().filter(|&&p| p == x).count() as u32;
        let layers = [Place::Resident, Place::Streamed, Place::Ram].map(count);
        let gone = u64::from(p.count(Place::Resident).saturating_sub(layers[0]));
        Ok(Self {
            stats: r.engine_stats()?,
            counters: r.sched.counters(),
            active: r.sched.active(),
            waiting: r.sched.waiting(),
            level: r.sched.level(),
            kv: [
                (used.0, l.global_blocks as usize),
                (used.1, l.local_blocks as usize),
            ],
            pcie_peak: r.pcie_peak,
            rho: p.rho,
            tiers: [
                v.kv_and_work + v.ring,
                v.draft,
                v.tier2,
                v.tier3.saturating_sub(gone * r.prepared.sizes.ffn_layer),
            ],
            layers,
        })
    }
}

/// 値の分布。
struct Histogram {
    bounds: &'static [f64],
    counts: Vec<u64>,
    sum: f64,
}

impl Histogram {
    fn new(bounds: &'static [f64]) -> Self {
        Self {
            bounds,
            counts: vec![0; bounds.len() + 1],
            sum: 0.0,
        }
    }
    fn add(&mut self, v: f64, n: u64) {
        let at = self.bounds.partition_point(|&b| b < v);
        self.counts[at] += n;
        self.sum += v * n as f64;
    }
    fn write(&self, name: &str, help: &str, out: &mut String) {
        head(out, name, "histogram", help);
        let mut n = 0;
        for (i, c) in self.counts.iter().enumerate() {
            n += c;
            let le = self.bounds.get(i).map_or("+Inf".into(), f64::to_string);
            line(out, &format!("{name}_bucket{{le=\"{le}\"}}"), n as f64);
        }
        line(out, &format!("{name}_sum"), self.sum);
        line(out, &format!("{name}_count"), n as f64);
    }
}

const STOPS: [Stop; 5] = [
    Stop::Token,
    Stop::MaxTokens,
    Stop::Context,
    Stop::Cancelled,
    Stop::Constraint,
];

struct State {
    /// 直近の状態。先頭が最も古い。
    recent: VecDeque<(Instant, Snapshot)>,
    ttft: Histogram,
    itl: Histogram,
    done: [u64; STOPS.len()],
    refused: u64,
    prompt: u64,
    reused: u64,
}

pub struct Metrics(Mutex<State>);

/// 速度や利用率を平均する長さ。
const WINDOW: Duration = Duration::from_secs(10);

impl Default for Metrics {
    fn default() -> Self {
        Self(Mutex::new(State {
            recent: VecDeque::new(),
            ttft: Histogram::new(&[0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]),
            itl: Histogram::new(&[0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 1.0, 2.0]),
            done: [0; STOPS.len()],
            refused: 0,
            prompt: 0,
            reused: 0,
        }))
    }
}

fn head(out: &mut String, name: &str, kind: &str, help: &str) {
    writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}").expect("String への書き込み");
}

fn line(out: &mut String, name: &str, v: f64) {
    writeln!(out, "{name} {v}").expect("String への書き込み");
}

impl Metrics {
    fn state(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn publish(&self, s: Snapshot) {
        let now = Instant::now();
        let mut m = self.state();
        // 窓の始まりより古いものは、1 つだけ残す
        while m.recent.get(1).is_some_and(|r| now - r.0 > WINDOW) {
            m.recent.pop_front();
        }
        m.recent.push_back((now, s));
    }
    pub fn refused(&self) {
        self.state().refused += 1;
    }
    pub fn first_token(&self, d: Duration) {
        self.state().ttft.add(d.as_secs_f64(), 1);
    }
    /// 前に届いてから `d` 後に、`n` 個が届いた。
    pub fn next_tokens(&self, d: Duration, n: u32) {
        let each = d.as_secs_f64() / f64::from(n.max(1));
        self.state().itl.add(each, n.into());
    }
    pub fn finished(&self, s: &Summary) {
        let mut m = self.state();
        let at = STOPS.iter().position(|&x| x == s.stop).unwrap_or(0);
        m.done[at] += 1;
        m.prompt += u64::from(s.prompt);
        m.reused += u64::from(s.reused);
    }

    pub fn render(&self) -> String {
        let m = self.state();
        let mut o = String::new();
        let out = &mut o;
        let zero = (Instant::now(), Snapshot::default());
        let (_, new) = m.recent.back().unwrap_or(&zero);
        let (at, old) = m.recent.front().unwrap_or(&zero);
        let c = &new.counters;
        let mut one = |name: &str, kind: &str, help: &str, v: f64| {
            head(out, name, kind, help);
            line(out, name, v);
        };
        // 累計
        for (name, help, v) in [
            (
                "basalt_generated_tokens_total",
                "生成したトークン",
                c.generated,
            ),
            (
                "basalt_prompt_tokens_total",
                "終わったリクエストの入力トークン",
                m.prompt,
            ),
            (
                "basalt_reused_tokens_total",
                "そのうち、以前の計算を使い回した分",
                m.reused,
            ),
            (
                "basalt_computed_tokens_total",
                "計算したトークン。候補と入力を含む",
                c.computed,
            ),
            (
                "basalt_draft_tokens_total",
                "投機で確かめた候補",
                c.proposed,
            ),
            (
                "basalt_draft_accepted_tokens_total",
                "そのうち当たった候補",
                c.accepted,
            ),
            (
                "basalt_preempted_total",
                "メモリの逼迫で中断したリクエスト",
                c.preempted,
            ),
            ("basalt_steps_total", "計算したステップ", new.stats.steps),
            (
                "basalt_refused_total",
                "受け付けられなかったリクエスト",
                m.refused,
            ),
        ] {
            one(name, "counter", help, v as f64);
        }
        one(
            "basalt_mask_seconds_total",
            "counter",
            "出力の制約のためのマスクの計算",
            c.mask_ns as f64 / 1e9,
        );
        // 直近の平均。止まっている間は 0
        let busy = new.active > 0;
        let s = new.stats.since(&old.stats);
        let ran = (s.step_ns + s.draft_ns) as f64 / 1e9;
        let wall = at.elapsed().as_secs_f64();
        let made = c.generated - old.counters.generated;
        let turns = c.turns - old.counters.turns;
        let ratio = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
        let live = |v: f64| {
            if busy || at.elapsed() < WINDOW {
                v
            } else {
                0.0
            }
        };
        for (name, help, v) in [
            (
                "basalt_tokens_per_second",
                "直近 10 秒の生成速度の合計",
                live(ratio(made as f64, wall)),
            ),
            (
                "basalt_accepted_length",
                "直近の、1 ステップで進んだトークン数",
                ratio(made as f64, turns as f64),
            ),
            (
                "basalt_step_seconds",
                "直近の、1 ステップの時間",
                ratio(s.step_ns as f64 / 1e9, s.steps as f64),
            ),
            (
                "basalt_pcie_utilization_ratio",
                "PCIe の実効利用率(計算中)",
                s.pcie_utilization(new.pcie_peak),
            ),
            (
                "basalt_gpu_utilization_ratio",
                "GPU が計算していた時間の割合(計算中)",
                s.gpu_utilization(),
            ),
            (
                "basalt_tier3_hit_ratio",
                "FFN のうち、VRAM に常駐する層で済んだ割合",
                s.tier3_hit_rate(),
            ),
            (
                "basalt_busy_ratio",
                "直近の、計算していた時間の割合",
                live(ratio(ran, wall).min(1.0)),
            ),
            (
                "basalt_rho",
                "毎ステップ読む重みのうち、VRAM に置いた割合",
                new.rho,
            ),
            (
                "basalt_requests_active",
                "進行中のリクエスト",
                new.active as f64,
            ),
            (
                "basalt_requests_waiting",
                "待っているリクエスト",
                new.waiting as f64,
            ),
            (
                "basalt_pressure_level",
                "メモリの逼迫による縮退の段階(0〜4)",
                f64::from(new.level as u8),
            ),
        ] {
            one(name, "gauge", help, v);
        }
        let mut many = |name: &str, kind: &str, help: &str, label: &str, v: &[(&str, f64)]| {
            head(out, name, kind, help);
            for (k, v) in v {
                line(out, &format!("{name}{{{label}=\"{k}\"}}"), *v);
            }
        };
        let tiers: Vec<_> = ["0", "1", "2", "3"]
            .into_iter()
            .zip(new.tiers.map(|b| b as f64))
            .collect();
        many(
            "basalt_tier_bytes",
            "gauge",
            "Tier ごとの VRAM",
            "tier",
            &tiers,
        );
        let layers: Vec<_> = ["resident", "streamed", "ram"]
            .into_iter()
            .zip(new.layers.map(f64::from))
            .collect();
        many(
            "basalt_ffn_layers",
            "gauge",
            "FFN の担当ごとの層の数",
            "place",
            &layers,
        );
        let kv = |f: fn((usize, usize)) -> usize| {
            [
                ("global", f(new.kv[0]) as f64),
                ("local", f(new.kv[1]) as f64),
            ]
        };
        many(
            "basalt_kv_blocks_used",
            "gauge",
            "使用中の KV のブロック",
            "kind",
            &kv(|k| k.0),
        );
        many(
            "basalt_kv_blocks",
            "gauge",
            "KV のブロックの総数",
            "kind",
            &kv(|k| k.1),
        );
        let mut done: Vec<(&str, f64)> = Vec::new();
        for (s, n) in STOPS.iter().zip(m.done) {
            match done.iter_mut().find(|d| d.0 == stop_name(*s)) {
                Some(d) => d.1 += n as f64,
                None => done.push((stop_name(*s), n as f64)),
            }
        }
        many(
            "basalt_requests_total",
            "counter",
            "終わったリクエスト",
            "outcome",
            &done,
        );
        m.ttft.write(
            "basalt_ttft_seconds",
            "受け付けてから最初のトークンまで",
            out,
        );
        m.itl.write("basalt_itl_seconds", "トークンの間隔", out);
        o
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histograms_are_cumulative() {
        let mut h = Histogram::new(&[1.0, 2.0]);
        h.add(0.5, 1);
        h.add(1.0, 2);
        h.add(9.0, 1);
        let mut s = String::new();
        h.write("x", "h", &mut s);
        assert_eq!(
            s,
            "# HELP x h\n# TYPE x histogram\nx_bucket{le=\"1\"} 3\nx_bucket{le=\"2\"} 3\n\
             x_bucket{le=\"+Inf\"} 4\nx_sum 11.5\nx_count 4\n"
        );
    }

    #[test]
    fn rates_cover_the_recent_window() {
        let m = Metrics::default();
        assert!(m.render().contains("basalt_tokens_per_second 0\n"));
        let at = |generated, turns, active| Snapshot {
            counters: Counters {
                generated,
                turns,
                ..Counters::default()
            },
            active,
            ..Snapshot::default()
        };
        m.publish(at(100, 50, 1));
        std::thread::sleep(Duration::from_millis(20));
        m.publish(at(130, 60, 1));
        let s = m.render();
        assert!(s.contains("basalt_accepted_length 3\n"), "{s}");
        assert!(s.contains("basalt_generated_tokens_total 130\n"));
        assert!(!s.contains("basalt_tokens_per_second 0\n"));
    }
}
