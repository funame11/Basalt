//! 合成モデルで PC の速さを測る。
//!
//! 重みの値がすべて 0 になる小さなモデルを、本物と同じエンジンで動かす。時間は重みの値によらない。
//! ただし、表を引く形式では、同じ場所ばかり読むと速くなるので、番号は乱数にする([`fill`])。
//! モデルのファイルは要らない。

use densil_core::{
    Encoding, Factors, LayerConfig, LinearConfig, ModelConfig, Result, Structure, TensorKind,
    TensorRole,
};
use densil_engine::{Backend, NONE, Native, NativeConfig, Pick, Sampling, SeqView, Step, Token};
use densil_format::dnst::{Blob, Entry, Index};
use densil_plan::speed::{MEASURED, Speed, TOKENS, Work, ram_form};
use densil_plan::{Machine, Place, Reserve, Speeds};
use std::time::{Duration, Instant};

const VOCAB: u32 = 32768;
/// 基準にする形式。ほかの形式は、これとの差で求める。
const BASE: Encoding = Encoding::Q4K;
/// すべての形式を測る T。間は、基準の形式との比で補う。
const COARSE: [u32; 4] = [1, 8, 16, 64];
/// 合成モデルの FFN の幅。固定分は、2 つの差から求める。
const SMALL: u32 = 8192;
const LARGE: u32 = 24576;

/// 測る PC と、計算に使うスレッドの数(0 なら自動)。
#[derive(Clone, Copy)]
struct Pc<'a>(&'a Machine, u32);

#[derive(Clone, Copy)]
pub(crate) struct Layer {
    pub place: Place,
    /// FFN の形式。Attention は、いつも基準の形式。
    pub ffn: Encoding,
    pub linear: bool,
}

const fn layer(place: Place, ffn: Encoding) -> Layer {
    Layer {
        place,
        ffn,
        linear: false,
    }
}

/// 重みのない目次。`d` と `ff` は 512 の倍数。
pub(crate) fn synthetic(d: u32, ff: u32, layers: &[Layer]) -> Index {
    let heads = d / LinearConfig::HEAD_DIM;
    let wide = heads.next_multiple_of(16);
    let model = ModelConfig {
        arch: "synthetic".into(),
        d_model: d,
        d_ff: ff,
        n_head: heads,
        n_kv_head: heads / 4,
        head_dim: 128,
        global: None,
        vocab: VOCAB,
        context: 256,
        norm_eps: 1e-6,
        post_norm_eps: 1e-6,
        logit_scale: 1.0,
        logit_softcap: None,
        layers: layers
            .iter()
            .map(|l| LayerConfig {
                window: None,
                rope_theta: Some(10_000.0),
                linear: l.linear,
                ..LayerConfig::default()
            })
            .collect(),
        structure: Structure {
            embed_norm: false,
            attn_gate: true,
            qk_norm: true,
            post_norm: false,
            half_rope: true,
            ..Structure::default()
        },
        factors: Factors::default(),
        rope_factors: Vec::new(),
        rope_dims: None,
        linear: layers.iter().any(|l| l.linear).then_some(LinearConfig {
            heads: wide,
            key_heads: wide / 2,
            kernel: 4,
        }),
    };
    let mut tensors = Vec::new();
    let mut add = |kind, layer: Option<usize>, encoding: Encoding, rows: u32, cols: u32| {
        let layer = layer.map(|l| l as u32);
        let len = encoding.bytes(rows as usize, cols as usize);
        tensors.push(Entry {
            name: TensorRole { kind, layer }.name(),
            encoding,
            first_row: 0,
            rows,
            cols,
            factor: None,
            blob: Blob {
                offset: 0,
                len: len.unwrap_or(0) as u64,
                blake3: String::new(),
            },
            from: Vec::new(),
        });
    };
    use TensorKind::*;
    let f = Encoding::F32;
    let (q, kv) = model.widths(None);
    add(TokenEmbd, None, BASE, VOCAB, d);
    add(OutputNorm, None, f, 1, d);
    add(Output, None, BASE, VOCAB, d);
    for (i, l) in layers.iter().enumerate() {
        let i = Some(i);
        add(AttnNorm, i, f, 1, d);
        if let Some(c) = model.linear.filter(|_| l.linear) {
            add(LinearIn, i, BASE, c.channels() + c.width(), d);
            add(LinearCtl, i, BASE, 2 * c.heads, d);
            add(LinearConv, i, f, c.channels(), c.kernel);
            add(LinearDecay, i, f, 1, c.heads);
            add(LinearBias, i, f, 1, c.heads);
            add(LinearNorm, i, f, 1, LinearConfig::HEAD_DIM);
            add(LinearOut, i, BASE, d, c.width());
        } else {
            for (kind, rows) in [(AttnQ, q), (AttnK, kv), (AttnV, kv), (AttnGate, q)] {
                add(kind, i, BASE, rows, d);
            }
            add(AttnOutput, i, BASE, d, q);
            add(AttnQNorm, i, f, 1, model.head_dim);
            add(AttnKNorm, i, f, 1, model.head_dim);
        }
        add(FfnNorm, i, f, 1, d);
        add(FfnGate, i, l.ffn, ff, d);
        add(FfnUp, i, l.ffn, ff, d);
        add(FfnDown, i, l.ffn, d, ff);
    }
    Index {
        name: "synthetic".into(),
        model,
        sampling: Default::default(),
        tensors,
        tokenizer: Blob {
            offset: 0,
            len: 0,
            blake3: String::new(),
        },
        draft: None,
        mtp: None,
        source: None,
    }
}

/// 1 ステップの時間の内訳(秒)。
struct Times {
    step: f64,
    /// RAM 側の層ごとの計算と、その前の GPU の計算。
    ram: Vec<f64>,
    gap: Vec<f64>,
    /// 転送の速さ(1 秒あたりのバイト数)。
    copy: f64,
}

struct Bench {
    engine: Native,
    index: Index,
}

/// 倍率はすべて 0 にし、表を引く形式では、その番号だけを乱数にする。値はどれも 0 になる。
fn fill(e: Encoding, b: &mut [u8]) {
    // 番号は先頭にまとまっている。256 個の重みごとの、番号と全体のバイト数
    let (codes, all) = match e {
        Encoding::Iq1S => (32, 50),
        Encoding::Iq1M => (32, 56),
        Encoding::Iq2Xxs => (64, 66),
        Encoding::Iq2Xs => (64, 74),
        Encoding::Iq2S => (64, 82),
        Encoding::Iq3Xxs => (96, 98),
        Encoding::Iq3S => (96, 110),
        _ => (0, 1),
    };
    let (codes, scales) = b.split_at_mut(b.len() / all * codes);
    scales.fill(0);
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for c in codes.as_chunks_mut::<8>().0 {
        // xorshift
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *c = x.to_le_bytes();
    }
}

fn middle(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// ばらつく時間の代表。ほかの処理の影響は遅いほうにだけ出るので、速いほうから 1/4 の値を使う。
fn typical(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[(v.len() - 1) / 4]
}

impl Bench {
    /// `streams` なら、RAM 側の層を、転送にも変えられるようにする。
    fn new(pc: Pc, d: u32, ff: u32, layers: &[Layer], streams: bool) -> Result<Self> {
        let Pc(m, threads) = pc;
        let index = synthetic(d, ff, layers);
        let budget = m.budget(Reserve::default(), None, None);
        let copies = |l: &Layer| match l.place {
            Place::Ram if streams => 1 << Place::Ram as u32 | 1 << Place::Streamed as u32,
            p => 1 << p as u32,
        };
        let c = NativeConfig {
            gpu: m.gpu.as_ref().map_or(String::new(), |g| g.uuid.clone()),
            context: 256,
            max_batch: 64,
            max_picks: 1,
            max_seqs: 1,
            global_blocks: 1,
            local_blocks: 1,
            threads,
            igpu: layers.iter().any(|l| l.place == Place::Ram),
            vram_budget: budget.vram,
            pinned_budget: budget.ram / 2,
            places: layers.iter().map(|l| l.place as u32).collect(),
            copies: layers.iter().map(copies).collect(),
            attn_streamed: vec![false; layers.len()],
            draft: None,
            states: 1,
            saved_states: 0,
        };
        let engine = Native::build(&index, &c, &mut |t, b| {
            fill(t.encoding, b);
            Ok(())
        })?;
        Ok(Self { engine, index })
    }

    /// GPU の動作周波数が上がるまで動かす。
    fn wake(&mut self, ms: u64) -> Result<()> {
        let start = Instant::now();
        while start.elapsed() < Duration::from_millis(ms) {
            self.repeat(64, 0, 1)?;
        }
        Ok(())
    }

    /// T トークンのステップを繰り返す。最初の `warm` 回は、分担の調整に使って数えない。
    fn time(&mut self, t: u32, warm: u32) -> Result<Times> {
        self.repeat(t, warm, 3)
    }

    fn repeat(&mut self, t: u32, warm: u32, least: usize) -> Result<Times> {
        const LIMIT: Duration = Duration::from_millis(50);
        let tokens: Vec<_> = (0..t)
            .map(|i| Token {
                id: i,
                seq: 0,
                parent: i.checked_sub(1).unwrap_or(NONE),
            })
            .collect();
        let step = Step {
            seqs: &[SeqView::default()],
            tokens: &tokens,
            picks: &[Pick {
                token: t - 1,
                mask: NONE,
                sampling: Sampling::GREEDY,
            }],
            masks: 0,
            logits: false,
        };
        let (mut steps, mut lines) = (Vec::new(), Vec::new());
        let mut start = (Instant::now(), self.engine.stats()?);
        for i in 0.. {
            if i == warm {
                start = (Instant::now(), self.engine.stats()?);
            }
            // 1 回が長ければ、2 回で足りる。層の数だけ値がとれるので、数は十分ある
            let (n, spent) = (steps.len(), start.0.elapsed());
            let least = if spent > 2 * LIMIT {
                least.min(2)
            } else {
                least
            };
            if n >= least && (least == 1 || spent > LIMIT || n == 8) {
                break;
            }
            if self.engine.limits().states > 0 {
                self.engine.copy_states(&[[NONE, 0]])?;
            }
            let before = self.engine.stats()?.step_ns;
            self.engine.run(&step)?;
            if i >= warm {
                steps.push((self.engine.stats()?.step_ns - before) as f64 / 1e9);
                lines.push(self.engine.timeline()?);
            }
        }
        let s = self.engine.stats()?.since(&start.1);
        let each = |f: &dyn Fn(&[densil_engine::LayerTime], usize) -> u64| -> Vec<f64> {
            (0..lines[0].len())
                .map(|k| typical(lines.iter().map(|l| f(l, k) as f64 / 1e9).collect()))
                .collect()
        };
        Ok(Times {
            step: typical(steps),
            ram: each(&|l, k| l[k].end - l[k].begin),
            gap: each(&|l, k| l[k].begin - k.checked_sub(1).map_or(0, |p| l[p].end)),
            copy: s.copy_bytes as f64 * 1e9 / s.copy_ns.max(1) as f64,
        })
    }
}

/// 負にならない範囲で、`rows` と係数の積が、値との比で最も `y` に近くなる係数。
fn fit<const N: usize>(rows: &[[f64; N]], y: &[f64]) -> [f64; N] {
    let mut x = [0.0; N];
    for _ in 0..20_000 {
        for k in 0..N {
            let (mut up, mut down) = (0.0, 0.0);
            for (r, y) in rows.iter().zip(y) {
                let rest: f64 = (0..N).filter(|&j| j != k).map(|j| r[j] * x[j]).sum();
                up += r[k] * (y - rest) / (y * y);
                down += r[k] * r[k] / (y * y);
            }
            x[k] = if down > 0.0 {
                (up / down).max(0.0)
            } else {
                0.0
            };
        }
    }
    x
}

/// [`TOKENS`] の値のうち、[`COARSE`] のもの。
fn coarse(v: &[f64]) -> [f64; COARSE.len()] {
    COARSE.map(|t| {
        v[TOKENS
            .iter()
            .position(|&x| x == t)
            .expect("COARSE is part of TOKENS")]
    })
}

/// [`COARSE`] の時間を、直線で補う。
fn between(v: &[f64], t: u32) -> f64 {
    let at = COARSE;
    let i = at.partition_point(|&a| a < t).clamp(1, at.len() - 1);
    let (a, b) = (f64::from(at[i - 1]), f64::from(at[i]));
    v[i - 1] + (v[i] - v[i - 1]) * (f64::from(t) - a) / (b - a)
}

/// すべてを GPU で計算するときの、T ごとの係数。
struct OnGpu {
    layer: f64,
    element: f64,
    weight: f64,
    linear: [f64; 2],
}

impl OnGpu {
    fn work(&self, w: &Work) -> f64 {
        w.total() * self.weight + w.elements * self.element
    }
}

/// 大きさの違うモデルの時間の差から、係数を求める。最後の値は、ステップごとの固定分。
fn on_gpu(m: Pc) -> Result<(Vec<OnGpu>, f64)> {
    let run = |d, ff, n, linear| -> Result<(Index, Vec<f64>)> {
        let one = Layer {
            linear,
            ..layer(Place::Resident, BASE)
        };
        let mut b = Bench::new(m, d, ff, &vec![one; n], false)?;
        b.wake(100)?;
        let v: Result<_> = TOKENS.iter().map(|&t| Ok(b.time(t, 1)?.step)).collect();
        Ok((b.index, v?))
    };
    let sizes = [
        (1024, 1024, 16),
        (1024, 16384, 8),
        (4096, 1024, 8),
        (4096, 16384, 4),
    ];
    let plain: Result<Vec<_>> = sizes.iter().map(|&(d, f, n)| run(d, f, n, false)).collect();
    let plain = plain?;
    let linear = [run(1024, 1024, 16, true)?, run(4096, 1024, 8, true)?];
    // 1 層分の仕事と、出力ヘッドの重み
    let shape = |i: &Index| {
        let (a, f) = (Work::attention(i, 0), Work::ffn(i, 0));
        let n = f64::from(i.model.n_layer());
        let w = (n * (a.total() + f.total()), n * (a.elements + f.elements));
        (n, w.0, w.1, Work::head(i).total())
    };
    let mut out: Vec<OnGpu> = Vec::new();
    let mut fixed = 0.0;
    for k in 0..TOKENS.len() {
        let head = |h: f64| out.first().map(|o| h * o.weight);
        let row = |i: &Index| {
            let (n, weights, elements, h) = shape(i);
            let own = if head(h).is_none() { h } else { 0.0 };
            [n, elements, weights + own, 1.0]
        };
        let rest = |i: &Index, y: f64| y - head(shape(i).3).unwrap_or(0.0);
        let rows: Vec<_> = plain.iter().map(|(i, _)| row(i)).collect();
        let y: Vec<_> = plain.iter().map(|(i, v)| rest(i, v[k])).collect();
        let x = fit(&rows, &y);
        // 線形 Attention は、同じ仕事の量からの超過で求める
        let more = linear.each_ref().map(|(i, v)| {
            let known: f64 = row(i).iter().zip(x).map(|(a, b)| a * b).sum();
            ((rest(i, v[k]) - known) / shape(i).0).max(1e-9)
        });
        let heads = linear.each_ref().map(|(i, _)| {
            let c = i.model.linear.expect("linear attention");
            [1.0, f64::from(c.heads)]
        });
        if k == 0 {
            fixed = x[3];
        }
        out.push(OnGpu {
            layer: x[0],
            element: x[1],
            weight: x[2],
            linear: fit(&heads, &more),
        });
    }
    Ok((out, fixed))
}

/// RAM 側の層と、GPU のいくつかの形式を測った結果。
struct Mixed {
    /// RAM 側の 1 層の時間と、間の GPU の時間。T の順。
    ram: Vec<f64>,
    handoff: Vec<f64>,
    gpu: Vec<(Encoding, Vec<f64>)>,
}

impl Mixed {
    fn keep_faster(&mut self, o: Self) {
        let least = |a: &mut Vec<f64>, b: Vec<f64>| {
            a.iter_mut().zip(b).for_each(|(a, b)| *a = a.min(b));
        };
        least(&mut self.ram, o.ram);
        least(&mut self.handoff, o.handoff);
        for (a, b) in self.gpu.iter_mut().zip(o.gpu) {
            least(&mut a.1, b.1);
        }
    }
}

/// RAM 側の層の間に、GPU で計算する層を挟んで測る。
fn mixed(b: &mut Bench, gpu: &[Encoding], at: &[u32], warm: u32) -> Result<Mixed> {
    let mut m = Mixed {
        ram: Vec::new(),
        handoff: Vec::new(),
        gpu: gpu.iter().map(|&e| (e, Vec::new())).collect(),
    };
    b.wake(200)?;
    let mut last = 0;
    for &t in at {
        let r = b.time(t, settle(&mut last, t, warm))?;
        m.ram.push(typical(r.ram));
        // 並びは、RAM、RAM、GPU、RAM、GPU、RAM、…、RAM
        let base = (r.gap[1] + r.gap[r.gap.len() - 1]) / 2.0;
        m.handoff.push(base);
        for (k, g) in m.gpu.iter_mut().enumerate() {
            g.1.push(r.gap[k + 2] - base);
        }
    }
    Ok(m)
}

/// 実際のモデルと同じくらい大きい層を、RAM 側で計算する。
fn large(m: Pc, form: Encoding) -> Result<Bench> {
    Bench::new(m, 4096, LARGE, &[layer(Place::Ram, form); 2], false)
}

/// RAM 側の 1 層の時間。`warm` 回は、内蔵 GPU との分担が落ち着くまでなので、数えない。
fn on_ram(b: &mut Bench, at: &[u32], warm: u32) -> Result<Vec<f64>> {
    let mut last = 0;
    let one = |&t: &u32| Ok(typical(b.time(t, settle(&mut last, t, warm))?.ram));
    at.iter().map(one).collect()
}

/// 分担は、2 のべき乗で区切った T ごとに決まる。前の T と同じ区間なら、もう落ち着いている。
fn settle(last: &mut u32, t: u32, warm: u32) -> u32 {
    let same = *last > 0 && last.next_power_of_two() == t.next_power_of_two();
    *last = t;
    if same { warm.min(1) } else { warm }
}

/// 転送しながら測った結果。どれも [`COARSE`] の順。
#[derive(Default)]
struct Sent {
    pcie: Vec<f64>,
    drag: Vec<f64>,
    /// 転送する層を挟んだときに延びた、RAM 側の層の間の時間。転送を待った T では `None`。
    more: Vec<Option<f64>>,
}

/// 転送の速さと、転送による遅れを測る。`b` は、転送にも変えられる RAM 側の層が 3 つ。
fn streaming(b: &mut Bench) -> Result<Sent> {
    let ffn = Work::ffn(&b.index, 0).weights;
    let bytes = |&(e, n): &(Encoding, f64)| e.bytes(1, 256).unwrap_or(0) as f64 / 256.0 * n;
    let bytes: f64 = ffn.iter().map(bytes).sum();
    let mut out = Sent::default();
    for &t in &COARSE {
        // 転送のあるなしを交互に測り、時間がたつにつれて変わる速さの影響を除く
        let [mut slower, mut copy, mut more] = [const { Vec::new() }; 3];
        let mut waited = false;
        for _ in 0..if t > 16 { 2 } else { 5 } {
            let mut time = |second: Place| {
                let places = [Place::Ram, second, Place::Ram];
                b.engine.set_places(&places.map(|p| p as u32))?;
                b.time(t, 1)
            };
            let sum = |v: &[f64]| v.iter().sum::<f64>();
            let (plain, r) = (time(Place::Ram)?, time(Place::Streamed)?);
            let (alone, slow) = (sum(&plain.ram) / 3.0, sum(&r.ram));
            // 余分にかかった時間の間に読めた層の数を、その間に送った層の数で割る
            let sent = (r.copy * slow / bytes).min(1.0);
            slower.push(((slow / alone - 2.0) / sent).clamp(0.0, 1.5));
            copy.push(r.copy / 1e9);
            more.push(r.gap[1] - (plain.gap[1] + plain.gap[2]));
            waited |= r.step < 1.1 * bytes / r.copy;
        }
        out.drag.push(middle(slower));
        out.pcie.push(middle(copy));
        out.more.push((!waited).then(|| typical(more)));
    }
    b.engine.set_places(&[Place::Ram as u32; 3])?;
    Ok(out)
}

fn bench(m: Pc, ram: Encoding, gpu: &[Encoding]) -> Result<Bench> {
    let side = layer(Place::Ram, ram);
    let mut v = vec![side, side];
    for &e in gpu {
        v.extend([layer(Place::Resident, e), side]);
    }
    v.push(side);
    Bench::new(m, 4096, SMALL, &v, false)
}

/// この PC の速さを測る。`progress` には、終わった割合を渡す。
pub fn measure(m: &Machine, threads: u32, progress: &mut dyn FnMut(f64)) -> Result<Speeds> {
    let m = Pc(m, threads);
    progress(0.0);
    // 1 つ残しておくと、作り直すたびに CUDA を初期化せずに済む
    let _keep = Bench::new(m, 1024, 1024, &[layer(Place::Resident, BASE)], false)?;
    let (flat, step_s) = on_gpu(m)?;
    progress(0.2);
    // 基準の形式は細かく測り、内蔵 GPU なしと、転送しながらの時間も測る
    let mut b = bench(m, BASE, &[BASE])?;
    let mut base = mixed(&mut b, &[BASE], &TOKENS, 3)?;
    // ほかの値の基準になるので、2 回測って、一時的な遅れを除く
    base.keep_faster(mixed(&mut b, &[BASE], &TOKENS, 0)?);
    let alone = coarse(&base.ram);
    let mut cpu = vec![1.0; COARSE.len()];
    if !b.engine.info()?.igpu.is_empty() {
        b.engine.set_igpu_share(Some((0.0, 0.0)))?;
        for (k, &t) in COARSE.iter().enumerate() {
            cpu[k] = typical(b.time(t, 1)?.ram) / alone[k];
        }
        b.engine.set_igpu_share(None)?;
    }
    drop(b);
    let sample = |ff| synthetic(4096, ff, &[layer(Place::Ram, BASE)]);
    let attn = Work::attention(&sample(SMALL), 0);
    let wide = Work::ffn(&sample(LARGE), 0);
    let (ffn, more) = (Work::ffn(&sample(SMALL), 0).total(), wide.total());
    let sides = [layer(Place::Ram, BASE); 3];
    let mut large_base = Bench::new(m, 4096, LARGE, &sides, true)?;
    let mut big = on_ram(&mut large_base, &TOKENS, 5)?;
    let sent = streaming(&mut large_base)?;
    progress(0.4);
    // GPU の、ほかの形式。VRAM の少ない PC でも入るよう、分けて測る。間の RAM 側は、最も軽い形式にする
    let rest: Vec<Encoding> = MEASURED.into_iter().filter(|&e| e != BASE).collect();
    let mut gpu = Vec::new();
    for some in rest.chunks(rest.len().div_ceil(3)) {
        // 基準の形式も入れて、その層との差を求める。差は、FFN の行列積だけになる
        let all = [&[BASE], some].concat();
        let mut b = bench(m, Encoding::Int4Group, &all)?;
        let mut r = mixed(&mut b, &all, &COARSE, 1)?.gpu;
        let same = r.remove(0).1;
        gpu.extend(r.into_iter().map(|(e, v)| {
            let more = v.iter().zip(&same).map(|(a, b)| (a - b) / ffn);
            (e, more.collect::<Vec<f64>>())
        }));
        progress(0.45 + 0.05 * gpu.len() as f64 / rest.len() as f64);
    }
    // RAM 側の、ほかの形式
    let forms = rest.iter().filter(|&&e| ram_form(e) == e);
    let forms: Vec<Encoding> = forms.copied().collect();
    let mut ram = Vec::new();
    for (n, &form) in forms.iter().enumerate() {
        // すべての基準になるので、時間をおいてもう 1 回測り、一時的な遅れを除く
        if n == forms.len() / 2 {
            let again = on_ram(&mut large_base, &TOKENS, 1)?;
            big.iter_mut().zip(again).for_each(|(a, b)| *a = a.min(b));
        }
        // CPU も内蔵 GPU も、16 トークンを超えると 1 トークンあたりの時間が変わらないので、比も変わらない
        let v = on_ram(&mut large(m, form)?, &COARSE[..3], 5)?;
        ram.push((form, v));
        progress(0.6 + 0.4 * ram.len() as f64 / forms.len() as f64);
    }
    let handoff = |k: usize| (base.handoff[k] - flat[k].work(&attn)).max(0.0);
    // 延びた分から、GPU で計算する FFN の分を除くと、遅れが残る
    let late = |(k, more): (usize, &Option<f64>)| {
        let i = TOKENS.iter().position(|&t| t == COARSE[k]).expect("TOKENS");
        let ffn = flat[i].work(&wide) + flat[i].layer - handoff(i);
        more.map_or(0.0, |s| (s - ffn).max(0.0))
    };
    let lag: Vec<f64> = sent.more.iter().enumerate().map(late).collect();
    let point = |(k, &t): (usize, &u32)| {
        let o = &flat[k];
        let scale = more / ffn;
        let side_s = ((scale * base.ram[k] - big[k]) / (scale - 1.0)).clamp(0.0, base.ram[k]);
        // 固定分を除いて、重み 1 個あたりにする
        let rate = |ratio: f64| (big[k] * ratio - side_s).max(0.0) / more;
        let other = ram.iter().map(|(e, v)| {
            let r: Vec<_> = v.iter().zip(coarse(&big)).map(|(a, b)| a / b).collect();
            (*e, rate(between(&[r[0], r[1], r[2], r[2]], t)))
        });
        let heavier = gpu
            .iter()
            .map(|(e, more)| (*e, (o.weight + between(more, t)).max(1e-13)));
        Speed {
            tokens: t.into(),
            layer_s: o.layer,
            handoff_s: handoff(k),
            element_s: o.element,
            linear_s: o.linear,
            side_s,
            gpu: [(BASE, o.weight)].into_iter().chain(heavier).collect(),
            ram: [(BASE, rate(1.0))].into_iter().chain(other).collect(),
            cpu_only: between(&cpu, t),
            pcie: between(&sent.pcie, t),
            drag: between(&sent.drag, t),
            lag_s: between(&lag, t),
        }
    };
    Ok(Speeds {
        points: TOKENS.iter().enumerate().map(point).collect(),
        step_s,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// RAM 側が 1 層で読む量。
    fn ram_bytes(i: &Index) -> f64 {
        let ffn = Work::ffn(i, 0).weights;
        let one = |&(e, n): &(Encoding, f64)| e.ram_bytes(1, 256).unwrap_or(0) as f64 / 256.0 * n;
        ffn.iter().map(one).sum()
    }

    /// 負にならない係数を、時間から求め直せる。
    #[test]
    fn fit_finds_the_coefficients() {
        let rows = [
            [16.0, 1.0, 2.0, 1.0],
            [8.0, 6.0, 3.0, 1.0],
            [8.0, 2.0, 9.0, 1.0],
            [4.0, 5.0, 30.0, 1.0],
        ];
        for want in [[0.3, 0.2, 0.1, 0.4], [0.0, 0.2, 0.1, 0.0]] {
            let y = rows.map(|r| r.iter().zip(want).map(|(a, b)| a * b).sum());
            let x = fit(&rows, &y);
            for (a, b) in x.iter().zip(want) {
                assert!((a - b).abs() < 0.01, "{x:?}");
            }
        }
    }

    /// 番号と倍率の境目は、形式の大きさと合っている。
    #[test]
    fn only_codes_are_random() {
        for e in MEASURED {
            let mut b = vec![1; e.bytes(32, 512).unwrap()];
            fill(e, &mut b);
            let last = b.iter().rposition(|&x| x != 0).map_or(0, |i| i + 1);
            assert!(last < b.len());
            let table = matches!(ram_form(e), Encoding::Iq1M | Encoding::Iq2S)
                || matches!(e, Encoding::Iq3S | Encoding::Iq3Xxs);
            assert_eq!(last > 0, table, "{e:?}");
        }
    }

    #[test]
    fn sharing_settles_once_per_range() {
        let mut last = 0;
        let warm = TOKENS.map(|t| settle(&mut last, t, 5));
        assert_eq!(warm, [5, 5, 5, 1, 5, 1, 1, 1, 5, 1]);
    }

    #[test]
    fn times_between_measurements_are_on_a_line() {
        let v = [1.0, 8.0, 32.0, 128.0];
        for (t, want) in [(1, 1.0), (4, 4.0), (8, 8.0), (12, 20.0), (64, 128.0)] {
            assert!((between(&v, t) - want).abs() < 1e-9);
        }
    }

    /// 重い形式で、層が多いほど、長くかかると見込む。測ったモデルにない形式でも見込める。
    #[test]
    fn heavier_models_are_expected_to_be_slower() {
        let s = Speeds::standard(Some((4, 8)));
        let time = |e: Encoding, n: usize, igpu: bool| {
            let i = synthetic(4096, 8192, &vec![layer(Place::Ram, e); n]);
            let ram = (ram_bytes(&i) * n as f64) as u64;
            let c = s.calibration(&i, ram, igpu);
            assert_eq!(c.points.len(), TOKENS.len());
            let p = &c.points[0];
            p.serial_s + ram as f64 / 1e9 / p.ram_side
        };
        let base = time(BASE, 4, true);
        assert!(time(BASE, 8, true) > 1.5 * base);
        assert!(time(Encoding::Q80, 4, true) > base);
        assert!(time(BASE, 4, false) > base);
        for e in MEASURED {
            assert!(time(e, 4, true) > 0.0);
        }
    }
}
