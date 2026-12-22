//! モデルを開き、配置を決め、計算エンジンを起動するまでの手順。

use basalt_core::{Error, Result};
use basalt_engine::{Backend, LayerTime, Native, NativeConfig, Sampling, Stats, Step};
use basalt_format::dnst::Dnst;
use basalt_plan::layout::{MAX_BATCH, MAX_OUTPUTS};
use basalt_plan::{Calibration, Machine, Plan, Request, Reserve, Sample, Sizes, plan};
use basalt_text::chat::ChatTemplate;
use basalt_text::tokenizer::Tokenizer;
use std::path::Path;

#[derive(Debug, Clone, Default)]
pub struct Options {
    /// 0 ならモデルの上限と 8192 の小さいほう。
    pub context: u32,
    pub vram_limit: Option<u64>,
    pub ram_limit: Option<u64>,
    /// 転送する層数。`None` なら自動。
    pub streamed: Option<u32>,
    pub no_igpu: bool,
    pub threads: u32,
    pub draft: bool,
}

/// 起動の前に分かること。ここまでは GPU で何も確保しない。
pub struct Prepared {
    pub file: Dnst,
    pub machine: Machine,
    pub context: u32,
    pub sizes: Sizes,
    pub calibration: Calibration,
    /// 係数がこの PC で測ったものか。
    pub calibrated: bool,
    pub plan: Plan,
    options: Options,
}

impl Prepared {
    pub fn new(path: &Path, o: &Options) -> Result<Self> {
        Self::on(Machine::detect()?, path, o)
    }

    pub fn on(machine: Machine, path: &Path, o: &Options) -> Result<Self> {
        let file = Dnst::open(path)?;
        if machine.gpu.is_none() {
            return Err(Error::unsupported("NVIDIA の GPU が見つかりません"));
        }
        let context = match o.context {
            0 => file.index.model.context.min(8192),
            n => n,
        };
        let sizes = Sizes::new(&file.index, context)?;
        let saved = Calibration::path().and_then(|p| Calibration::load(&p, &key(&machine, o)));
        let calibrated = saved.is_some();
        let calibration = saved.unwrap_or_default();
        let budget = machine.budget(Reserve::default(), o.vram_limit, o.ram_limit);
        let request = Request {
            draft: o.draft && file.index.draft.is_some(),
            streamed: o.streamed,
            ..Request::default()
        };
        let plan = plan(&sizes, budget, request, &calibration)?;
        Ok(Self {
            file,
            machine,
            context,
            sizes,
            calibration,
            calibrated,
            plan,
            options: o.clone(),
        })
    }

    /// 重みを読み込み、計算できる状態にする。`progress` には読み込んだバイト数を渡す。
    pub fn start(self, progress: &mut dyn FnMut(u64)) -> Result<Runtime> {
        self.plan.check_runnable()?;
        let spec = self.file.tokenizer()?;
        let tokenizer = Tokenizer::new(&spec)?;
        let chat = match &spec.chat_template {
            Some(t) => Some(ChatTemplate::new(t, tokenizer.bos_text())?),
            None => None,
        };
        let config = NativeConfig {
            context: self.context,
            max_batch: MAX_BATCH.min(self.context),
            max_outputs: MAX_OUTPUTS.min(self.context),
            threads: self.options.threads,
            igpu: !self.options.no_igpu,
            vram_budget: self.plan.vram.total(),
            pinned_budget: self.plan.ram.pinned,
            places: self.plan.layers.iter().map(|&p| p as u32).collect(),
        };
        let engine = Native::load(&self.file, &config, progress)?;
        Ok(Runtime {
            engine,
            tokenizer,
            chat,
            prepared: self,
        })
    }
}

/// 較正した値を使い回せる条件。
fn key(m: &Machine, o: &Options) -> String {
    let gpu = m.gpu.as_ref().map_or("", |g| &g.name);
    format!("v1 / {gpu} / threads {} / igpu {}", o.threads, !o.no_igpu)
}

pub struct Runtime {
    pub engine: Native,
    pub tokenizer: Tokenizer,
    pub chat: Option<ChatTemplate>,
    pub prepared: Prepared,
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
    /// 決まった内容の T トークンのステップを 1 回計算し、かかった秒数を返す。
    pub fn step(&mut self, t: u32) -> Result<f64> {
        let tokens: Vec<u32> = (0..t).map(|i| 1000 + i * 37).collect();
        let outputs = [t - 1];
        let step = Step {
            tokens: &tokens,
            position: 0,
            outputs: &outputs,
            sampling: Sampling::GREEDY,
            masked: false,
            logits: false,
        };
        let before = self.engine.stats()?.step_ns;
        self.engine.run(&step)?;
        Ok((self.engine.stats()?.step_ns - before) as f64 / 1e9)
    }

    /// T トークンのステップを `rounds` 回計算する。最初の 4 回は分担の調整に使い、結果に入れない。
    pub fn time_step(&mut self, t: u32, rounds: u32) -> Result<(Vec<f64>, Sample)> {
        for _ in 0..4 {
            self.step(t)?;
        }
        let first = self.engine.stats()?;
        let mut times = (0..rounds)
            .map(|_| self.step(t))
            .collect::<Result<Vec<_>>>()?;
        times.sort_by(f64::total_cmp);
        let last = self.engine.stats()?;
        let p = &self.prepared.plan;
        let gpu_ffn = p.layers.len() as u32 - p.count(basalt_plan::Place::Ram);
        Ok((times, sample(&last.since(&first), gpu_ffn)))
    }

    /// いまの配置で時間を測り、係数を求めて保存する。
    pub fn calibrate(&mut self) -> Result<Vec<Timing>> {
        let mut samples = Vec::new();
        for t in [1, 4, 8, 16, 64] {
            samples.push((f64::from(t), self.time_step(t, 6)?.1));
        }
        let p = &self.prepared;
        let c = Calibration::measured(key(&p.machine, &p.options), &samples, &p.calibration)?;
        if let Some(path) = Calibration::path() {
            c.save(&path)?;
        }
        self.prepared.calibration = c;
        self.prepared.calibrated = true;
        self.verify(&[1, 8, 64])
    }

    /// 予測と実測を比べる。
    pub fn verify(&mut self, tokens: &[u32]) -> Result<Vec<Timing>> {
        let mut v = Vec::new();
        for &t in tokens {
            let (m, _) = self.time_step(t, 9)?;
            let p = &self.prepared;
            let gpu = p.plan.layers.len() as u32 - p.plan.count(basalt_plan::Place::Ram);
            let ram = &p.plan.ram;
            let predicted = p
                .calibration
                .predict(ram.shared, ram.pinned, gpu, t.into())?;
            v.push(Timing {
                tokens: t,
                predicted_s: predicted.step_s,
                measured_s: [m[m.len() / 2], m[0], m[m.len() - 1]],
            });
        }
        Ok(v)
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
