use super::*;
use densil_engine::{DraftLimits, MockBackend, mock::mix};
use proptest::prelude::*;
use std::collections::HashMap;
use std::ops::ControlFlow;
use std::time::Duration;

const VOCAB: u32 = 500;

fn limits(context: u32, blocks: u32) -> Limits {
    Limits {
        vocab: VOCAB,
        context,
        max_batch: 64,
        max_picks: 32,
        max_seqs: 8,
        global_blocks: blocks,
        local_blocks: blocks,
        window: 300,
        states: 0,
        saved_states: 0,
        draft: Some(DraftLimits {
            depth: 15,
            top_k: 4,
            chain: false,
        }),
    }
}

/// 途中の長さへ戻せない状態を持つモデル。
fn linear(l: Limits, saved_states: u32) -> Limits {
    Limits {
        window: 0,
        states: l.max_seqs,
        saved_states,
        ..l
    }
}

/// 列全体で決まるトークンを出す。1 つでも取り違えると、その先がすべて変わる。
fn hashed(h: &[u32]) -> u32 {
    let x = h.iter().fold(7, |a, &t| mix(a ^ u64::from(t)));
    (x % u64::from(VOCAB)) as u32
}

fn seconds(t: u32) -> f64 {
    0.12 + 0.006 * f64::from(t)
}

struct World {
    b: MockBackend,
    s: Scheduler,
    out: HashMap<Id, Vec<u32>>,
    done: HashMap<Id, Summary>,
}

impl World {
    fn with(l: Limits, c: Config, model: fn(&[u32]) -> u32) -> Self {
        let clock = |t| Duration::from_secs_f64(seconds(t));
        let b = MockBackend::new(l, Box::new(model), Box::new(clock));
        let times = StepTimes::new((1..=l.max_batch).map(seconds).collect(), 0.02);
        let s = Scheduler::new(&b, c, times);
        Self {
            b,
            s,
            out: HashMap::new(),
            done: HashMap::new(),
        }
    }
    fn new(active: usize, speculation: Speculation) -> Self {
        let c = Config {
            max_active: active,
            speculation,
            ..Config::default()
        };
        Self::with(limits(4096, 64), c, hashed)
    }
    fn step(&mut self) -> usize {
        let events = self.s.step(&mut self.b).unwrap();
        for e in &events {
            match *e {
                Event::Token { id, output } => self.out.entry(id).or_default().push(output.token),
                Event::Done { id, summary } => {
                    assert!(self.done.insert(id, summary).is_none(), "終わるのは 1 度");
                }
            }
        }
        self.audit();
        events.len()
    }
    fn audit(&self) {
        let t: Vec<_> = self.s.active.iter().map(|a| &a.track).collect();
        self.s.kv.audit(&t);
        if let Some(s) = &self.s.small {
            s.audit();
        }
    }
    /// 4 回に 3 回ほど本体と同じ答えを出す、小型モデルを付ける。
    fn add_small(&mut self, l: Limits) {
        let model = |h: &[u32]| {
            let right = hashed(h);
            let wrong = mix(h.len() as u64 * 31 + u64::from(right)).is_multiple_of(4);
            (right + u32::from(wrong)) % VOCAB
        };
        let clock = |_| Duration::from_millis(5);
        let b = MockBackend::new(l, Box::new(model), Box::new(clock));
        self.s.small = Some(Small::new(Box::new(b)));
    }
    fn finish(&mut self) {
        for _ in 0..100_000 {
            if self.s.is_idle() {
                return;
            }
            self.step();
        }
        panic!("終わらない");
    }
}

fn request(prompt: Vec<u32>, max_tokens: u32) -> Request {
    Request {
        prompt,
        params: Params {
            max_tokens,
            sampling: Sampling::GREEDY,
            stops: Vec::new(),
        },
    }
}

/// 生成した列全体で、許すトークンが決まる制約。`limit` 個を超えると失敗する。
#[derive(Clone)]
struct Picky {
    seen: Vec<u32>,
    limit: usize,
}

impl Picky {
    fn new(limit: usize) -> Self {
        Self {
            seen: Vec::new(),
            limit,
        }
    }
    fn allows(&self, t: u32) -> bool {
        let h = self.seen.iter().fold(3, |a, &t| mix(a ^ u64::from(t)));
        mix(h ^ u64::from(t)) % 5 < 2
    }
}

impl Constraint for Picky {
    fn push(&mut self, token: u32) -> Result<bool> {
        if self.seen.len() >= self.limit {
            return Err(Error::invalid("制約の限界"));
        }
        let ok = self.allows(token);
        if ok {
            self.seen.push(token);
        }
        Ok(ok)
    }
    fn pop(&mut self, n: usize) -> Result<()> {
        self.seen.truncate(self.seen.len() - n);
        Ok(())
    }
    fn mask(&mut self, out: &mut [u32]) -> Result<()> {
        out.fill(0);
        for t in (0..VOCAB).filter(|&t| self.allows(t)) {
            out[t as usize / 32] |= 1 << (t % 32);
        }
        Ok(())
    }
}

/// 定義どおりに 1 つずつ計算した答え。
fn expected(r: &Request, context: usize, rule: Option<Picky>) -> (Vec<u32>, Stop) {
    let mut rule = rule;
    let (mut h, mut out) = (r.prompt.clone(), Vec::new());
    loop {
        let s = &r.params.sampling;
        let noise = match s.temperature {
            0.0 => 0,
            _ => mix(s.seed ^ mix(h.len() as u64)) as u32 % 3,
        };
        let mut t = (hashed(&h) + noise) % VOCAB;
        if let Some(c) = &mut rule {
            // 模擬実装は、禁止されたトークンの次に番号の大きいものを選ぶ
            while !c.allows(t) {
                t = (t + 1) % VOCAB;
            }
            c.seen.push(t);
        }
        out.push(t);
        h.push(t);
        if r.params.stops.contains(&t) {
            return (out, Stop::Token);
        }
        if out.len() == r.params.max_tokens as usize {
            return (out, Stop::MaxTokens);
        }
        if h.len() > context {
            return (out, Stop::Context);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]
    /// いつ、いくつ、どんな長さで来ても、投機の有無や途中の縮退によらず、単独の答えと一致する。
    #[test]
    fn batching_and_speculation_never_change_the_answer(
        active in 1usize..8,
        speculation in prop::sample::select(vec![Speculation::Off, Speculation::Ngram, Speculation::Auto]),
        requests in prop::collection::vec(
            (0u32..3, 1usize..620, 1u32..40, any::<bool>(), 0usize..6, 0u32..12, any::<bool>()), 1..12),
        levels in prop::collection::vec((0usize..6, 0usize..5), 0..4),
        saved in prop::sample::select(vec![None, Some(0u32), Some(1), Some(4)]),
        small in prop::sample::select(vec![None, Some((640u32, false)), Some((300, false)), Some((640, true))]),
    ) {
        const CONTEXT: usize = 640;
        let c = Config { max_active: active, speculation, ..Config::default() };
        let l = limits(CONTEXT as u32, 14);
        let l = saved.map_or(l, |n| linear(l, n));
        let mut w = World::with(l, c, hashed);
        if let Some((context, stateful)) = small {
            let l = Limits { draft: None, ..limits(context, 14) };
            w.add_small(if stateful { linear(l, 0) } else { l });
        }
        let mut want = Vec::new();
        let mut levels = levels.into_iter();
        for (family, n, most, random, wait, stop, picky) in requests {
            let prompt = (0..n as u32).map(|i| (family * 7 + i / 3) % VOCAB).collect();
            let mut r = request(prompt, most);
            r.params.sampling.seed = u64::from(stop);
            r.params.sampling.temperature = if random { 1.0 } else { 0.0 };
            // 40 個ほどのうちのどれかが出たら終わる
            r.params.stops = (0..stop).map(|i| i * 11).collect();
            let rule = picky.then(|| Picky::new(usize::MAX));
            let answer = expected(&r, CONTEXT, rule.clone());
            let rule = rule.map(|p| Box::new(p) as Box<dyn Constraint>);
            want.push((w.s.submit_with(r, rule).unwrap(), answer));
            for _ in 0..wait {
                w.step();
            }
            if let Some((n, level)) = levels.next() {
                use Level::*;
                w.s.set_level([Normal, HoldNew, FewerActive, NarrowSpeculation, ShrinkVram][level]);
                for _ in 0..n {
                    w.step();
                }
            }
        }
        w.finish();
        for (id, (tokens, stop)) in want {
            prop_assert_eq!(&w.out[&id], &tokens);
            prop_assert_eq!(w.done[&id].stop, stop);
            prop_assert_eq!(w.done[&id].generated as usize, tokens.len());
        }
        w.s.forget();
        prop_assert_eq!(w.s.kv_used(), (0, 0));
    }
}

#[test]
fn a_small_model_drafts_after_catching_up() {
    let run = |small: bool| {
        let l = Limits {
            draft: None,
            ..limits(4096, 64)
        };
        let mut w = World::with(l, Config::default(), hashed);
        if small {
            w.add_small(l);
        }
        // 長い入力と短い入力を、同時に進める
        let long = (0..1500).map(|i| i % VOCAB).collect();
        let a = w.s.submit(request(long, 200)).unwrap();
        let b = w.s.submit(request(vec![5; 9], 200)).unwrap();
        w.finish();
        let c = w.s.counters();
        let out = [w.out[&a].clone(), w.out[&b].clone()];
        (out, c.generated as f64 / c.turns as f64, w)
    };
    let (plain, _, _) = run(false);
    let (fast, gain, mut w) = run(true);
    assert_eq!(plain, fast);
    // 4 回に 3 回当たるなら、平均で 4 トークンほど進める
    assert!(gain > 2.5, "{gain}");
    assert!(w.s.small.as_ref().unwrap().spent_ns() > 0);
    // 会話の続きは、小型モデルも前の計算を使い回す
    let mut next: Vec<u32> = (0..1500).map(|i| i % VOCAB).collect();
    next.extend(&fast[0]);
    let id = w.s.submit(request(next, 50)).unwrap();
    w.finish();
    assert!(w.done[&id].reused > 1600);
}

#[test]
fn drafts_follow_the_constraint() {
    let run = |picky: bool| {
        let mut w = World::new(1, Speculation::Auto);
        w.b.accuracy = 100;
        let rule = picky.then(|| Box::new(Picky::new(usize::MAX)) as Box<dyn Constraint>);
        w.s.submit_with(request(vec![5; 9], 300), rule).unwrap();
        w.finish();
        w.s.counters()
    };
    let (free, picky) = (run(false), run(true));
    assert_eq!((free.masks, picky.generated), (0, 300));
    // 選ぶ位置ごとに 1 つ。許されない候補は、計算する前に除かれる
    assert_eq!(picky.masks, picky.proposed + picky.turns);
    assert!(picky.accepted > 0);
}

#[test]
fn a_failing_constraint_ends_only_its_request() {
    let mut w = World::new(3, Speculation::Auto);
    let ok = request(vec![1; 40], 60);
    let want = expected(&ok, 4096, None);
    let a = w.s.submit(ok).unwrap();
    let rule = Box::new(Picky::new(25));
    let b =
        w.s.submit_with(request(vec![2; 40], 60), Some(rule))
            .unwrap();
    w.finish();
    assert_eq!((&w.out[&a], w.done[&a].stop), (&want.0, want.1));
    assert_eq!(w.done[&b].stop, Stop::Constraint);
    assert!(w.out[&b].len() <= 25);
    w.s.forget();
    assert_eq!(w.s.kv_used(), (0, 0));
}

#[test]
fn requests_finish_in_order_and_none_starves() {
    let mut w = World::new(4, Speculation::Auto);
    let first = w.s.submit(request(vec![1; 900], 60)).unwrap();
    let mut ids = vec![first];
    let mut last = HashMap::new();
    let mut step = 0;
    // 短いリクエストが絶え間なく来ても、長いものが進み続ける
    while !w.done.contains_key(&first) {
        if w.s.waiting() < 3 {
            let p = vec![2 + ids.len() as u32 % 400; 10];
            ids.push(w.s.submit(request(p, 20)).unwrap());
        }
        let before: HashMap<_, _> = w.out.iter().map(|(k, v)| (*k, v.len())).collect();
        w.step();
        step += 1;
        assert!(step < 200, "長いリクエストが終わらない");
        for (id, v) in &w.out {
            if v.len() > *before.get(id).unwrap_or(&0) {
                let gap = step - last.insert(*id, step).unwrap_or(step);
                assert!(gap <= 1, "生成が始まれば、毎ステップ 1 つ以上進む");
            }
        }
    }
    w.finish();
    // 同じ大きさのリクエストは、受け付けた順に始まる
    let mut start: Vec<_> = ids[1..].to_vec();
    start.sort_by_key(|i| i.0);
    assert_eq!(start, ids[1..]);
    assert_eq!(w.done.len(), ids.len());
}

#[test]
fn long_prompts_do_not_stall_others() {
    for limit in [0.25, 0.4] {
        let mut w = World::new(4, Speculation::Auto);
        w.s.config.itl_limit_s = limit;
        let a = w.s.submit(request(vec![3; 5], 100)).unwrap();
        while w.out.get(&a).is_none_or(|v| v.len() < 3) {
            w.step();
        }
        let long =
            w.s.submit(request((0..3000).map(|i| i % 499).collect(), 5))
                .unwrap();
        let (mut steps, mut worst) = (0, 0.0f64);
        while !w.done.contains_key(&a) {
            let t = w.b.now();
            w.step();
            worst = worst.max((w.b.now() - t).as_secs_f64());
            steps += 1;
        }
        assert!(worst <= limit * 1.001, "{worst} > {limit}");
        // 待たせる側も止めない
        let track = w.s.active.iter().find(|x| x.job.id == long);
        assert!(track.is_none_or(|x| x.track.len() >= 4 * (steps - 1)));
        w.finish();
    }
}

#[test]
fn a_shared_system_prompt_is_computed_once() {
    let mut w = World::new(4, Speculation::Off);
    let system: Vec<u32> = (0..1000).map(|i| i % 97).collect();
    let ids: Vec<_> = (0..4)
        .map(|i| {
            let mut p = system.clone();
            p.extend([200 + i; 20]);
            w.s.submit(request(p, 4)).unwrap()
        })
        .collect();
    w.finish();
    // 共通部分 1000 + 固有 4 × 20 + 生成 4 × 3
    assert_eq!(w.s.counters().computed, 1000 + 80 + 12);
    let reused: Vec<_> = ids.iter().map(|i| w.done[i].reused).collect();
    assert_eq!(reused, [0, 1000, 1000, 1000]);
    // 終わった後の続きの会話も、前の計算を使う
    let mut p = system.clone();
    p.extend([200; 20]);
    p.extend(&w.out[&ids[0]]);
    p.extend([9; 5]);
    let id = w.s.submit(request(p, 1)).unwrap();
    w.finish();
    assert_eq!(w.done[&id].reused, 1023);
}

/// 線形 Attention の状態も、同じ書き出しと、会話の続きで使い回す。
#[test]
fn saved_states_are_shared_like_the_cache() {
    let c = || Config {
        max_active: 4,
        speculation: Speculation::Off,
        ..Config::default()
    };
    let mut w = World::with(linear(limits(4096, 64), 8), c(), hashed);
    let system: Vec<u32> = (0..1000).map(|i| i % 97).collect();
    let prompt = |i: u32| [&system[..], &[200 + i; 20]].concat();
    let ids: Vec<_> = (0..4)
        .map(|i| w.s.submit(request(prompt(i), 4)).unwrap())
        .collect();
    w.finish();
    let reused: Vec<_> = ids.iter().map(|i| w.done[i].reused).collect();
    assert_eq!(reused, [0, 1000, 1000, 1000]);
    let next = [prompt(3), w.out[&ids[3]].clone(), vec![9; 5]].concat();
    let id = w.s.submit(request(next, 1)).unwrap();
    w.finish();
    assert_eq!(w.done[&id].reused, 1023);

    // 残す場所がなければ、待たずにそれぞれ計算する
    let mut w = World::with(linear(limits(4096, 64), 0), c(), hashed);
    let ids: Vec<_> = (0..4)
        .map(|i| w.s.submit(request(prompt(i), 4)).unwrap())
        .collect();
    w.finish();
    assert!(ids.iter().all(|i| w.done[i].reused == 0));
}

#[test]
fn cancelling_releases_everything() {
    let mut w = World::new(4, Speculation::Auto);
    let c = w.s.canceller();
    for i in 0..1000u32 {
        let a =
            w.s.submit(request(vec![i % 400; 5 + i as usize % 300], 50))
                .unwrap();
        let b = w.s.submit(request(vec![i % 7; 40], 3)).unwrap();
        for _ in 0..i % 4 {
            w.step();
        }
        c.cancel(a);
        w.step();
        assert_eq!(w.done.get(&a).map(|s| s.stop), Some(Stop::Cancelled));
        assert!(w.s.active.iter().all(|x| x.job.id != a));
        c.cancel(a); // 終わったものへの取り消しは無害
        if i % 2 == 0 {
            c.cancel(b);
        }
        w.finish();
        assert!(w.done.contains_key(&b));
    }
    w.s.forget();
    assert_eq!(w.s.kv_used(), (0, 0));
    assert!(w.s.shared.live().jobs.is_empty());
}

#[test]
fn cancelling_from_another_thread_interrupts_the_step() {
    let mut w = World::new(2, Speculation::Auto);
    let id = w.s.submit(request(vec![1; 50], 1_000_000)).unwrap();
    let c = w.s.canceller();
    std::thread::scope(|s| {
        s.spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            c.cancel(id);
        });
        w.finish();
    });
    assert_eq!(w.done[&id].stop, Stop::Cancelled);
}

#[test]
fn speculation_pays_off_in_virtual_time() {
    let run = |speculation, fixed, accuracy| {
        let mut w = World::new(1, speculation);
        w.s.config.fixed_tokens = fixed;
        w.b.accuracy = accuracy;
        w.s.submit(request(vec![5; 9], 2000)).unwrap();
        w.finish();
        2000.0 / w.b.now().as_secs_f64()
    };
    for accuracy in [85, 60, 35] {
        let off = run(Speculation::Off, None, accuracy);
        let auto = run(Speculation::Auto, None, accuracy);
        let fixed = [4, 8, 16, 24].map(|t| run(Speculation::Auto, Some(t), accuracy));
        let best = fixed.iter().copied().fold(off, f64::max);
        assert!(
            auto >= 0.95 * best,
            "{accuracy}: 自動 {auto:.2}、固定 {fixed:.2?}、なし {off:.2}"
        );
    }
    // まったく当たらなければ、ドラフトを休んで、ほぼ投機なしの速さになる
    let (off, auto) = (
        run(Speculation::Off, None, 0),
        run(Speculation::Auto, None, 0),
    );
    assert!(auto > 0.9 * off, "{auto} / {off}");
}

#[test]
fn pressure_reduces_the_load_step_by_step() {
    let mut w = World::new(4, Speculation::Auto);
    for i in 0..6 {
        w.s.submit(request(vec![i; 30], 200)).unwrap();
    }
    w.step();
    assert_eq!(w.s.active(), 4);
    w.s.set_level(Level::FewerActive);
    w.step();
    assert_eq!((w.s.active(), w.s.waiting()), (2, 4));
    w.s.set_level(Level::NarrowSpeculation);
    let drafts = w.b.stats().unwrap().drafts;
    for _ in 0..5 {
        w.step();
        assert!(w.b.batches[w.b.batches.len() - 1] <= 4);
    }
    assert_eq!(w.b.stats().unwrap().drafts, drafts);
    w.s.set_level(Level::Normal);
    w.step();
    assert_eq!(w.s.active(), 4);
    assert_eq!(w.s.counters().preempted, 2);
    w.finish();
}

#[test]
fn bad_requests_are_refused_and_others_continue() {
    let mut w = World::with(limits(64, 1), Config::default(), hashed);
    let ok = w.s.submit(request(vec![1; 10], 5)).unwrap();
    for r in [
        request(vec![], 1),
        request(vec![1], 0),
        request(vec![1; 64], 1),
        request(vec![VOCAB], 1),
    ] {
        assert!(matches!(w.s.submit(r), Err(Error::Invalid(_))));
    }
    w.s.config.max_waiting = 1;
    // 次のステップで始まる 1 件と、待つ 1 件までは受け付ける
    w.s.submit(request(vec![1], 1)).unwrap();
    assert!(w.s.submit(request(vec![1], 1)).is_err(), "待ち行列の上限");
    w.finish();
    assert_eq!(w.out[&ok].len(), 5);
    let mut small = World::with(limits(1024, 2), Config::default(), hashed);
    assert!(
        small.s.submit(request(vec![1; 500], 100)).is_err(),
        "KV の上限"
    );
    small.s.submit(request(vec![1; 500], 12)).unwrap();
    small.finish();
}

#[test]
fn the_simple_entry_point_stops_when_asked() {
    let mut w = World::new(1, Speculation::Auto);
    let mut n = 0;
    let r = w.s.run(&mut w.b, request(vec![1, 2, 3], 50), &mut |_| {
        n += 1;
        if n == 7 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    });
    let s = r.unwrap();
    assert_eq!((n, s.stop), (7, Stop::Cancelled));
}
