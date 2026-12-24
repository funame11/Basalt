//! モデルを開き、配置を決め、計算エンジンを起動するまでの手順と、実行中の調整。

use crate::pressure::{Level, Memory, Pressure};
use crate::sched::{Config, Event, Request, Scheduler, Summary};
use crate::small::Small;
use crate::timing::StepTimes;
use crate::tuner::Tuner;
use densil_core::{Drafter, Error, ModelConfig, Result, pick, tr};
use densil_engine::{
    Backend, LayerTime, NONE, Native, NativeConfig, Output, Pick, Sampling, SeqView, Stats, Step,
    Token,
};
use densil_format::dnst::{Dnst, Draft, Index};
use densil_plan::layout::{KV_BLOCK, MAX_BATCH};
use densil_plan::speed::Known;
use densil_plan::{Calibration, Machine, Place, Plan, Reserve, Sample, Shape, Sizes, Speeds, plan};
use densil_text::chat::ChatTemplate;
use densil_text::tokenizer::Tokenizer;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct Options {
    /// 1 つのリクエストの長さの上限。0 ならモデルの上限と 8192 の小さいほう。
    pub context: u32,
    /// 同時に進めるリクエストの数。
    pub parallel: u32,
    /// すべてのリクエストを合わせて KV に置くトークン数。0 なら自動。
    pub kv_tokens: u32,
    /// 使う GPU の番号か名前。`None` なら、VRAM の最も大きいもの。
    pub gpu: Option<String>,
    pub vram_limit: Option<u64>,
    pub ram_limit: Option<u64>,
    /// 転送する層数。`None` なら自動。
    pub streamed: Option<u32>,
    pub no_igpu: bool,
    pub threads: u32,
    /// ドラフターがあれば使う。
    pub draft: bool,
    /// 使うドラフターの種類。`None` なら自動。
    pub drafter: Option<Drafter>,
    /// 候補を作る小型モデルの `.dnst`。指定すると、モデルに付いているドラフターの代わりに使う。
    pub small: Option<PathBuf>,
    /// 担当とメモリの使い方を、実行中に見直す。
    pub adapt: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            context: 0,
            parallel: 1,
            kv_tokens: 0,
            gpu: None,
            vram_limit: None,
            ram_limit: None,
            streamed: None,
            no_igpu: false,
            threads: 0,
            draft: true,
            drafter: None,
            small: None,
            adapt: true,
        }
    }
}

/// 時間の見込みの根拠。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Basis {
    /// ふつうの PC を想定した値。
    Standard,
    /// 合成モデルで測った、この PC の速さ。
    Measured,
    /// このモデルを動かして測った値。
    Calibrated,
}

/// 保存してある、この PC の速さ。なければ標準の値。
fn speeds(m: &Machine) -> (Speeds, Basis) {
    let load = || match Speeds::load(&Speeds::path()?, &m.hardware().ok()?.fingerprint()) {
        Known::Same(s) => Some(s),
        _ => None,
    };
    match load() {
        Some(s) => (s, Basis::Measured),
        None => {
            let link = m.gpu.as_ref().and_then(|g| g.link);
            (Speeds::standard(link), Basis::Standard)
        }
    }
}

/// モデルの目次と PC の状態から決まること。重みがまだ手元になくても求まる。
pub struct Forecast {
    pub machine: Machine,
    pub shape: Shape,
    pub sizes: Sizes,
    pub calibration: Calibration,
    /// 係数の求め方。
    pub basis: Basis,
    /// `plan.predicted` が、1 ステップに計算すると見込むトークン数。
    pub tokens: f64,
    pub plan: Plan,
    /// 使うドラフター。
    pub drafter: Option<Drafter>,
    /// 使う小型モデルの、同時に扱う量と VRAM の大きさ。
    small: Option<(Shape, u64)>,
    /// 候補を 1 回求める時間の見込み。
    draft_s: f64,
    options: Options,
}

/// 起動の前に分かること。ここまでは GPU で何も確保しない。
pub struct Prepared {
    pub file: Dnst,
    small: Option<Dnst>,
    pub forecast: Forecast,
}

impl std::ops::Deref for Prepared {
    type Target = Forecast;
    fn deref(&self) -> &Forecast {
        &self.forecast
    }
}

impl Forecast {
    /// `small` は、候補を作る小型モデル。`o.small` は見ない。
    pub fn new(
        machine: Machine,
        index: &Index,
        small: Option<&Index>,
        o: &Options,
    ) -> Result<Self> {
        if machine.gpu.is_none() {
            return Err(Error::unsupported(pick(
                "no NVIDIA GPU was found",
                "NVIDIA の GPU が見つかりません",
            )));
        }
        let model = &index.model;
        let context = match o.context {
            0 => model.context.min(8192),
            n => n,
        };
        // 使えないドラフターは外して、投機なしで続ける
        let mut notes = Vec::new();
        let kind = |d: &&Draft| o.drafter.is_none_or(|k| k == d.config.kind);
        let small = small.filter(|_| o.draft);
        let mut found = index
            .drafters()
            .filter(|_| o.draft && small.is_none())
            .filter(kind);
        let draft = found.find(|d| match d.check(model) {
            Ok(()) => true,
            Err(e) => {
                notes.push(tr!(
                    "Running without the drafter ({e})",
                    "ドラフターを使わずに動かします({e})"
                ));
                false
            }
        });
        if o.draft && draft.is_none() && small.is_none() && notes.is_empty() {
            notes.push(
                pick(
                    "This model has no drafter, so it runs without one",
                    "このモデルにはドラフターがないため、使わずに動かします",
                )
                .into(),
            );
        }
        let config = draft.map(|d| &d.config);
        let shape = Shape::new(model, config, context, o.parallel, o.kv_tokens)?;
        let mut sizes = Sizes::new(index, draft, shape);
        let extra = match small {
            Some(s) => {
                check_small(&s.model, model)?;
                let context = context.min(s.model.context);
                let kv = shape.global_blocks * KV_BLOCK;
                let shape = Shape::new(&s.model, None, context, o.parallel, kv)?;
                let own = Sizes::new(s, None, shape);
                sizes.draft = own.all_in_vram();
                sizes.embedding += own.embedding;
                Some((shape, sizes.draft))
            }
            None => None,
        };
        let saved = Calibration::path(&name(model, &sizes))
            .and_then(|p| Calibration::load(&p, &key(&machine, o, model, &sizes)));
        let (speeds, basis) = speeds(&machine);
        let basis = saved.as_ref().map_or(basis, |_| Basis::Calibrated);
        let calibration = saved.unwrap_or_else(|| {
            let ram = sizes.ffn.iter().map(|f| f.ram).sum();
            speeds.calibration(index, ram, !o.no_igpu)
        });
        let draft_s = match (small, draft) {
            (Some(s), _) => {
                let p = speeds.calibration(s, 0, false).at(4.0);
                p.serial_s + f64::from(s.model.n_layer()) * p.gpu_ffn_s
            }
            (None, Some(d)) => speeds.draft_s(index, d),
            (None, None) => 0.0,
        };
        let budget = machine.budget(Reserve::default(), o.vram_limit, o.ram_limit);
        let drafts = draft.is_some() || extra.is_some();
        let each = if drafts { 8 } else { 1 };
        // 投機ありの単一は 8 前後、相乗りでは合計 16 前後になる(docs/DESIGN.md 6.4、6.5)
        let tokens = f64::from((each * o.parallel).min(16));
        let request = densil_plan::Request {
            tokens,
            // 入力と出力が同じ長さで、投機ありなら 1 ステップに 3 トークンほど進むと見込む
            prefill: if drafts { 3.0 } else { 1.0 } / 64.0,
            draft: drafts,
            streamed: o.streamed,
            ..Default::default()
        };
        let mut plan = plan(&sizes, budget, request, &calibration)?;
        plan.notes.splice(0..0, notes);
        if extra.is_some() && !plan.draft {
            let mut p = Self::new(machine, index, None, o)?;
            let m = pick(
                "The small model for drafting does not fit in VRAM, so it is not used",
                "候補を作る小型モデルは、VRAM に載らないため使いません",
            );
            p.plan.notes.insert(0, m.into());
            return Ok(p);
        }
        // 外したドラフターの分は、KV と作業領域も小さくする
        if let Some(d) = draft.filter(|_| !plan.draft) {
            // DFlash-2 が載らなくても、ずっと小さい MTP なら載ることがある
            let smaller = d.config.kind == Drafter::Dflash2 && index.mtp.is_some();
            let mtp = smaller && o.drafter.is_none();
            let o = Options {
                draft: mtp,
                drafter: mtp.then_some(Drafter::Mtp),
                ..o.clone()
            };
            let notes = plan.notes;
            let mut p = Self::new(machine, index, None, &o)?;
            p.plan.notes = match p.drafter {
                None => notes,
                Some(_) => vec![
                    pick(
                        "The DFlash-2 drafter does not fit in VRAM, so the smaller MTP is used instead",
                        "DFlash-2 が VRAM に載らないため、小さい MTP を使います",
                    )
                    .into(),
                ],
            };
            return Ok(p);
        }
        Ok(Self {
            machine,
            shape,
            sizes,
            calibration,
            basis,
            tokens,
            drafter: draft.filter(|_| plan.draft).map(|d| d.config.kind),
            small: extra,
            draft_s,
            plan,
            options: o.clone(),
        })
    }

    /// 1 件だけを進めるときの、1 秒あたりのトークン数の見込み。
    pub fn speed(&self) -> f64 {
        // 1 ステップに進むトークン数と、候補を求める回数(docs/BASELINE.md)
        let (gain, rounds) = match self.drafter {
            Some(Drafter::Dflash2) => (4.0, 1.0),
            Some(Drafter::Mtp) => (3.5, 5.0),
            None if self.small.is_some() => (3.3, 5.0),
            None => (1.0, 0.0),
        };
        gain / (self.plan.predicted.step_s + rounds * self.draft_s)
    }
}

impl Prepared {
    pub fn new(path: &Path, o: &Options) -> Result<Self> {
        Self::on(Machine::detect(o.gpu.as_deref())?, path, o)
    }

    pub fn on(machine: Machine, path: &Path, o: &Options) -> Result<Self> {
        let file = Dnst::open(path)?;
        let path = o.small.as_ref().filter(|_| o.draft);
        let small = path.map(|p| Dnst::open(p)).transpose()?;
        if let Some(s) = &small {
            same_vocab(&file, s)?;
        }
        let index = small.as_ref().map(|s| &s.index);
        let forecast = Forecast::new(machine, &file.index, index, o)?;
        Ok(Self {
            file,
            small: small.filter(|_| forecast.small.is_some()),
            forecast,
        })
    }

    /// 読み込む重みのバイト数。
    pub fn total_bytes(&self) -> u64 {
        let i = &self.file.index;
        let draft = i.drafters().filter(|d| Some(d.config.kind) == self.drafter);
        let all = i.tensors.iter().chain(draft.flat_map(|d| &d.tensors));
        let small = self.small.iter().flat_map(|s| &s.index.tensors);
        all.chain(small).map(|t| t.blob.len).sum()
    }

    /// 小型モデルを、すべて VRAM に読み込む。
    fn start_small(&self, progress: &mut dyn FnMut(u64)) -> Result<Option<Small>> {
        let Some((file, (s, vram))) = self.small.as_ref().zip(self.forecast.small) else {
            return Ok(None);
        };
        let n = file.index.model.layers.len();
        let native = NativeConfig {
            gpu: self
                .machine
                .gpu
                .as_ref()
                .map_or(String::new(), |g| g.uuid.clone()),
            context: s.context,
            max_batch: MAX_BATCH.min(s.context),
            max_picks: s.picks,
            max_seqs: s.sequences,
            global_blocks: s.global_blocks,
            local_blocks: s.local_blocks,
            threads: 1,
            igpu: false,
            vram_budget: vram,
            pinned_budget: 0,
            places: vec![Place::Resident as u32; n],
            copies: vec![1 << Place::Resident as u32; n],
            attn_streamed: vec![false; n],
            draft: None,
            states: s.sequences,
            saved_states: 0,
        };
        let engine = Native::load(file, &native, progress)?;
        Ok(Some(Small::new(Box::new(engine))))
    }

    fn tuner(&self) -> Tuner {
        let p = &self.plan;
        let o = &self.options;
        let fixed = o.streamed.is_some() || !o.adapt;
        let fixed = fixed.then(|| p.count(Place::Streamed));
        Tuner::new(&self.calibration, p, &self.sizes, fixed)
    }

    /// 重みを読み込み、計算できる状態にする。`progress` には読み込んだバイト数を渡す。
    pub fn start(self, config: Config, progress: &mut dyn FnMut(u64)) -> Result<Runtime> {
        let spec = self.file.tokenizer()?;
        let tokenizer = Tokenizer::new(&spec)?;
        let chat = match &spec.chat_template {
            Some(t) => Some(ChatTemplate::new(
                t,
                tokenizer.bos_text(),
                tokenizer.eos_text(),
            )?),
            None => None,
        };
        let (s, p) = (self.shape, &self.plan);
        let native = NativeConfig {
            gpu: self
                .machine
                .gpu
                .as_ref()
                .map_or(String::new(), |g| g.uuid.clone()),
            context: s.context,
            max_batch: MAX_BATCH.min(s.context),
            max_picks: s.picks,
            max_seqs: s.sequences,
            global_blocks: s.global_blocks,
            local_blocks: s.local_blocks,
            threads: self.options.threads,
            igpu: !self.options.no_igpu,
            vram_budget: p.vram.total(),
            pinned_budget: p.pinned_pool + p.ram.attn,
            places: p.layers.iter().map(|&p| p as u32).collect(),
            copies: p.copies(),
            attn_streamed: p.attn_streamed.clone(),
            draft: self.drafter,
            states: s.sequences,
            saved_states: p.saved_states,
        };
        let small = self.start_small(progress)?;
        let engine = Native::load(&self.file, &native, progress)?;
        let config = Config {
            max_active: s.sequences as usize,
            ..config
        };
        let tuner = self.tuner();
        let times = StepTimes::new(tuner.predict(MAX_BATCH), self.draft_s);
        let mut sched = Scheduler::new(&engine, config, times);
        sched.tuner = Some(tuner);
        sched.small = small;
        let now = Instant::now();
        let wanted = self.options.gpu.clone();
        Ok(Runtime {
            pcie_peak: engine.info()?.pcie_peak,
            adapt: Adapt {
                start: now,
                checked: now,
                pressure: Pressure::default(),
                log: Vec::new(),
            },
            probe: Box::new(move || {
                let m = Machine::detect(wanted.as_deref())?;
                Ok((m.gpu.map_or(0, |g| g.vram_available), m.ram_available))
            }),
            engine,
            sched,
            tokenizer,
            chat,
            prepared: self,
        })
    }
}

fn not_a_pair(why: &str) -> Error {
    Error::unsupported(tr!(
        "the small model cannot draft for this model ({why}). Choose one from the same family",
        "この小型モデルでは、候補を作れません({why})。同じ系列のモデルを選んでください"
    ))
}

/// 小型モデルが、本体の候補を作れる形か。
fn check_small(small: &ModelConfig, main: &ModelConfig) -> Result<()> {
    match (small.vocab, main.vocab) {
        (a, b) if a == b => Ok(()),
        (a, b) => Err(not_a_pair(&tr!(
            "its vocabulary has {a} tokens instead of {b}",
            "語彙の大きさが {a} で、本体の {b} と違います"
        ))),
    }
}

/// 番号が同じトークンを表すことを確かめる。違うモデルの候補は、当たらないうえに誤って見える。
fn same_vocab(main: &Dnst, small: &Dnst) -> Result<()> {
    check_small(&small.index.model, &main.index.model)?;
    let (a, b) = (main.tokenizer()?, small.tokenizer()?);
    if a.tokens == b.tokens && a.hf_json == b.hf_json {
        return Ok(());
    }
    let (a, b) = (Tokenizer::new(&a)?, Tokenizer::new(&b)?);
    match a.agrees(&b, main.index.model.vocab as usize) {
        true => Ok(()),
        false => Err(not_a_pair(pick(
            "its vocabulary is different",
            "語彙が違います",
        ))),
    }
}

/// 計算の量が同じモデルに、同じ名前を付ける。
fn name(c: &ModelConfig, s: &Sizes) -> String {
    // 同じ構造でも、量子化が違えば速さが違う
    let size = s.weights() >> 20;
    format!("{}-{}x{}-{size}", c.arch, c.n_layer(), c.d_model)
}

/// 較正した値を使い回せる条件。
fn key(m: &Machine, o: &Options, c: &ModelConfig, s: &Sizes) -> String {
    let gpu = m.gpu.as_ref().map_or("", |g| &g.name);
    format!(
        "v6 / {} / {gpu} / threads {} / igpu {}",
        name(c, s),
        o.threads,
        !o.no_igpu
    )
}

/// 空きメモリ(VRAM、RAM)のバイト数を調べる関数。
pub type Probe = Box<dyn FnMut() -> Result<(u64, u64)>>;

/// 実行中の見直し。
struct Adapt {
    start: Instant,
    checked: Instant,
    pressure: Pressure,
    log: Vec<String>,
}

pub struct Runtime {
    pub engine: Native,
    pub sched: Scheduler,
    pub tokenizer: Tokenizer,
    pub chat: Option<ChatTemplate>,
    pub prepared: Prepared,
    /// 単独で測った PCIe の転送速度(バイト/秒)。
    pub pcie_peak: f64,
    /// 差し替えると、メモリの逼迫を試せる。
    pub probe: Probe,
    adapt: Adapt,
}

/// ある T での、予測と実測。
#[derive(Debug, Clone, Copy)]
pub struct Timing {
    pub tokens: u32,
    pub predicted_s: f64,
    /// 測ったステップの中央値、最小、最大。
    pub measured_s: [f64; 3],
}

impl Runtime {
    pub fn engine_stats(&self) -> Result<Stats> {
        let mut s = self.engine.stats()?;
        s.draft_ns += self.sched.small.as_ref().map_or(0, Small::spent_ns);
        Ok(s)
    }

    /// 受け付けたリクエストを 1 ステップ進める。
    pub fn step(&mut self) -> Result<Vec<Event>> {
        if self.prepared.options.adapt {
            self.watch_memory()?;
        }
        self.sched.step(&mut self.engine)
    }

    /// 1 つのリクエストを最後まで進める。`on_token` が Break を返せば取り消す。
    pub fn generate(
        &mut self,
        r: Request,
        on_token: &mut dyn FnMut(Output) -> ControlFlow<()>,
    ) -> Result<Summary> {
        let me = self.sched.submit(r)?;
        let mut open = true;
        loop {
            for e in self.step()? {
                match e {
                    Event::Token { id, output } if id == me && open => {
                        if on_token(output).is_break() {
                            open = false;
                            self.sched.canceller().cancel(me);
                        }
                    }
                    Event::Done { id, summary } if id == me => return Ok(summary),
                    _ => {}
                }
            }
        }
    }

    /// 前回呼んでからの、担当と縮退の変更の記録。
    pub fn take_log(&mut self) -> Vec<String> {
        std::mem::take(&mut self.adapt.log)
    }

    /// `layers` 層を VRAM から外した担当にする。0 で元に戻る。
    pub fn evict(&mut self, layers: u32) -> Result<()> {
        let Some(t) = &mut self.sched.tuner else {
            return Ok(());
        };
        t.evict(layers);
        let ids: Vec<u32> = t.places().iter().map(|&p| p as u32).collect();
        let times = t.predict(MAX_BATCH);
        self.engine.set_places(&ids)?;
        self.sched.times.replace(times);
        Ok(())
    }

    /// 空きメモリを 1 秒ごとに調べ、足りなければ段階的に縮小し、余裕が戻れば元に戻す。
    pub fn watch_memory(&mut self) -> Result<()> {
        if self.adapt.checked.elapsed().as_secs_f64() < 1.0 {
            return Ok(());
        }
        self.adapt.checked = Instant::now();
        let (vram, ram) = (self.probe)()?;
        self.react(vram, ram)
    }

    /// 空きの量に応じて、縮退の段階を進めるか戻す。
    fn react(&mut self, vram: u64, ram: u64) -> Result<()> {
        const MIB: u64 = 1 << 20;
        let tuner = self.sched.tuner.as_ref();
        let evicted = tuner.map_or(0, Tuner::evicted);
        let back = tuner.map_or(0, Tuner::evicted_bytes);
        let state = if vram < 32 * MIB || ram < 512 * MIB {
            Memory::Tight
        } else if vram >= 64 * MIB + back && ram >= 1024 * MIB {
            Memory::Ample
        } else {
            Memory::Fair
        };
        let changed = self
            .adapt
            .pressure
            .update(self.adapt.start.elapsed(), state);
        let level = self.adapt.pressure.level();
        if let Some(l) = changed {
            self.sched.set_level(l);
            self.adapt.log.push(tr!(
                "Free memory is now {} MiB of VRAM and {} MiB of RAM; pressure level changed to {l:?}",
                "メモリの空きが VRAM {} MiB、RAM {} MiB になり、縮退の段階を {l:?} に変更",
                vram / MIB,
                ram / MIB
            ));
        }
        let plan = &self.prepared.plan;
        let resident = plan.count(Place::Resident);
        let want = match state {
            // 不足が RAM だけなら、VRAM を空けても意味がない
            Memory::Tight if level == Level::ShrinkVram && plan.backed && vram < 32 * MIB => {
                (evicted + 1).min(resident)
            }
            _ if level < Level::ShrinkVram => 0,
            _ => evicted,
        };
        if want != evicted {
            if let Err(e) = self.evict(want) {
                // 戻せるだけの空きがなかった。減らしたまま続ける
                self.evict(evicted)?;
                self.adapt.log.push(tr!(
                    "Cannot bring layers back to VRAM ({e})",
                    "VRAM の層を戻せません({e})"
                ));
            } else {
                self.adapt.log.push(tr!(
                    "Layers kept in VRAM changed from {} to {}",
                    "VRAM に常駐する層を {} から {} に変更",
                    resident - evicted,
                    resident - want
                ));
            }
        }
        Ok(())
    }

    /// 決まった内容の T トークンのステップを 1 回計算し、かかった秒数を返す。KV は変わらない。
    pub fn time_once(&mut self, t: u32) -> Result<f64> {
        let tokens: Vec<_> = (0..t)
            .map(|i| Token {
                id: 1000 + i * 37,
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
        if self.engine.limits().states > 0 {
            self.engine.copy_states(&[[NONE, 0]])?;
        }
        let before = self.engine.stats()?.step_ns;
        self.engine.run(&step)?;
        Ok((self.engine.stats()?.step_ns - before) as f64 / 1e9)
    }

    /// `streamed` 層を転送する配置で、T トークンのステップを測る。
    fn sample(&mut self, streamed: u32, t: u32) -> Result<Sample> {
        let places = self.prepared.plan.rebalanced(streamed);
        let ids: Vec<u32> = places.iter().map(|&p| p as u32).collect();
        self.engine.set_places(&ids)?;
        let (_, mut s) = self.time_step(t, 4)?;
        let in_ram = places.iter().filter(|&&p| p == Place::Ram).count();
        s.gpu_ffn = (places.len() - in_ram) as u32;
        Ok(s)
    }

    /// T トークンのステップを `rounds` 回計算する。最初の 4 回は分担の調整に使い、結果に入れない。
    pub fn time_step(&mut self, t: u32, rounds: u32) -> Result<(Vec<f64>, Sample)> {
        for _ in 0..4 {
            self.time_once(t)?;
        }
        let first = self.engine.stats()?;
        let mut times = (0..rounds)
            .map(|_| self.time_once(t))
            .collect::<Result<Vec<_>>>()?;
        times.sort_by(f64::total_cmp);
        let last = self.engine.stats()?;
        let p = &self.prepared.plan;
        let gpu_ffn = p.layers.len() as u32 - p.count(Place::Ram);
        Ok((times, sample(&last.since(&first), gpu_ffn)))
    }

    /// 転送が少ない配置と多い配置で時間を測り、係数を求めて保存する。
    pub fn calibrate(&mut self) -> Result<Vec<Timing>> {
        let most = self.prepared.plan.movable.iter().filter(|&&m| m).count() as u32;
        // 転送しうる層の、平均の大きさ
        let (plan, sizes) = (&self.prepared.plan, &self.prepared.sizes);
        let sent = sizes.load(&plan.rebalanced(most)).sent;
        let layer = sent as f64 / f64::from(most.max(1));
        let mut samples = Vec::new();
        // CPU は 8 トークン、GPU は 16 トークンずつ計算するので、時間は T に対して段になる
        for t in [1, 4, 8, 9, 10, 11, 16, 17, 24, 25, 32, 33, 64] {
            let few = self.sample(2.min(most), t)?;
            // 転送が律速にならない範囲で、最も多くする
            let step = few.step_s / few.steps as f64;
            let pcie = few.copy_bytes as f64 / few.copy_s.max(1e-9);
            let many = (0.75 * step * pcie / layer) as u32;
            samples.push((f64::from(t), [few, self.sample(many.min(most), t)?]));
        }
        let start: Vec<u32> = self
            .prepared
            .plan
            .layers
            .iter()
            .map(|&p| p as u32)
            .collect();
        self.engine.set_places(&start)?;
        let p = &self.prepared;
        let c = Calibration::measured(
            key(&p.machine, &p.options, &p.file.index.model, &p.sizes),
            &samples,
            &p.calibration,
        )?;
        if let Some(path) = Calibration::path(&name(&p.file.index.model, &p.sizes)) {
            c.save(&path)?;
        }
        self.prepared.forecast.calibration = c;
        self.prepared.forecast.basis = Basis::Calibrated;
        self.verify(&[1, 8, 64])
    }

    /// 予測と実測を比べる。
    pub fn verify(&mut self, tokens: &[u32]) -> Result<Vec<Timing>> {
        let predicted = self.predicted()?;
        let mut v = Vec::new();
        for &t in tokens {
            let (m, _) = self.time_step(t, 9)?;
            v.push(Timing {
                tokens: t,
                predicted_s: predicted[t as usize - 1],
                measured_s: [m[m.len() / 2], m[0], m[m.len() - 1]],
            });
        }
        Ok(v)
    }

    /// 起動時の配置のまま動かすときの、T = 1 から順の予測。
    fn predicted(&self) -> Result<Vec<f64>> {
        let (p, s) = (&self.prepared.plan, &self.prepared.sizes);
        let c = &self.prepared.calibration;
        let time = |t: u32| p.step(s, c, &p.layers, t.into()).step_s;
        Ok((1..=MAX_BATCH).map(time).collect())
    }

    pub fn timeline(&self) -> Result<Vec<LayerTime>> {
        self.engine.timeline()
    }
}

fn sample(s: &Stats, gpu_ffn: u32) -> Sample {
    let sec = |ns: u64| ns as f64 / 1e9;
    Sample {
        steps: s.steps,
        step_s: sec(s.step_ns),
        ram_s: sec(s.ram_ns),
        ram_bytes: s.ram_bytes,
        copy_s: sec(s.copy_ns),
        copy_bytes: s.copy_bytes,
        gpu_ffn,
    }
}
