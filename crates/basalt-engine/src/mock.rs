//! GPU も共有ライブラリも使わない模擬実装。時間は実際には待たず、仮想の時計を進める。

use crate::{Backend, Limits, Output, Stats, Step, StepResult, Ticket, check};
use basalt_core::{Error, Result};
use std::time::Duration;

/// ここまでのトークン列から、次のトークンを決める関数。
pub type Model = Box<dyn FnMut(&[u32]) -> u32>;
/// トークン数から、1 ステップの所要時間を決める関数。
pub type Clock = Box<dyn Fn(u32) -> Duration>;

pub struct MockBackend {
    limits: Limits,
    model: Model,
    clock: Clock,
    history: Vec<u32>,
    pending: Option<Pending>,
    next: u64,
    now: Duration,
    stats: Stats,
}

struct Pending {
    ticket: Ticket,
    choices: Vec<u32>,
    logits: bool,
    /// マスクを待っているか、受け取ったマスク。
    mask: Option<Option<Vec<u32>>>,
}

impl MockBackend {
    pub fn new(limits: Limits, model: Model, clock: Clock) -> Self {
        Self {
            limits,
            model,
            clock,
            history: Vec::new(),
            pending: None,
            next: 1,
            now: Duration::ZERO,
            stats: Stats::default(),
        }
    }

    /// 仮想の現在時刻。
    pub fn now(&self) -> Duration {
        self.now
    }

    fn pending(&mut self, t: Ticket) -> Result<&mut Pending> {
        self.pending
            .as_mut()
            .filter(|p| p.ticket == t)
            .ok_or_else(|| Error::invalid("投入していないステップの番号"))
    }
}

impl Backend for MockBackend {
    fn limits(&self) -> Limits {
        self.limits
    }

    fn submit(&mut self, step: &Step) -> Result<Ticket> {
        if self.pending.is_some() {
            return Err(Error::invalid("前のステップが終わっていません"));
        }
        check(step, self.limits, self.history.len() as u32)?;
        self.history.truncate(step.position as usize);
        let mut choices = Vec::new();
        for (i, &t) in step.tokens.iter().enumerate() {
            self.history.push(t);
            if step.outputs.contains(&(i as u32)) {
                choices.push((self.model)(&self.history) % self.limits.vocab);
            }
        }
        let n = step.tokens.len() as u32;
        let d = (self.clock)(n);
        self.now += d;
        self.stats.steps += 1;
        self.stats.tokens += u64::from(n);
        self.stats.step_ns += d.as_nanos() as u64;
        let ticket = Ticket(self.next);
        self.next += 1;
        self.pending = Some(Pending {
            ticket,
            choices,
            logits: step.logits,
            mask: step.masked.then_some(None),
        });
        Ok(ticket)
    }

    fn set_mask(&mut self, ticket: Ticket, bits: &[u32]) -> Result<()> {
        let words = self.limits.vocab.div_ceil(32) as usize;
        let p = self.pending(ticket)?;
        match &mut p.mask {
            Some(m @ None) if bits.len() == words => *m = Some(bits.to_vec()),
            _ => return Err(Error::invalid("マスクの長さか、渡す順序")),
        }
        Ok(())
    }

    fn wait(&mut self, ticket: Ticket) -> Result<StepResult> {
        let vocab = self.limits.vocab;
        if matches!(self.pending(ticket)?.mask, Some(None)) {
            return Err(Error::invalid("マスクを渡す前に完了を待っています"));
        }
        let p = self.pending.take().expect("直前に確かめた");
        let mask = p.mask.flatten();
        let allowed = |t: u32| {
            mask.as_ref()
                .is_none_or(|m| m[t as usize / 32] >> (t % 32) & 1 == 1)
        };
        let mut r = StepResult::default();
        for c in p.choices {
            // 望みのトークンが禁止されていれば、次に番号の大きい許可されたトークンを選ぶ
            let token = (0..vocab)
                .map(|i| (c + i) % vocab)
                .find(|&t| allowed(t))
                .ok_or_else(|| Error::invalid("選べるトークンがないマスク"))?;
            r.outputs.push(Output {
                token,
                logprob: 0.0,
            });
            if p.logits {
                r.logits
                    .extend((0..vocab).map(|t| if t == c { 0.0 } else { -100.0 }));
            }
        }
        Ok(r)
    }

    fn stats(&self) -> Result<Stats> {
        Ok(self.stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Sampling;

    const LIMITS: Limits = Limits {
        vocab: 100,
        context: 32,
        max_batch: 8,
        max_outputs: 4,
        window: 4,
    };

    /// 直前のトークン + 1 を出す。
    fn mock() -> MockBackend {
        MockBackend::new(
            LIMITS,
            Box::new(|h| h[h.len() - 1] + 1),
            Box::new(|n| Duration::from_millis(100 + u64::from(n))),
        )
    }

    fn step<'a>(tokens: &'a [u32], position: u32, outputs: &'a [u32]) -> Step<'a> {
        Step {
            tokens,
            position,
            outputs,
            sampling: Sampling::GREEDY,
            masked: false,
            logits: false,
        }
    }

    #[test]
    fn virtual_time_and_rewind() {
        let mut m = mock();
        let r = m.run(&step(&[5, 6, 7], 0, &[0, 2])).unwrap();
        let t: Vec<_> = r.outputs.iter().map(|o| o.token).collect();
        assert_eq!(t, [6, 8]);
        m.run(&step(&[9], 1, &[0])).unwrap();
        assert_eq!(m.history, [5, 9]);
        assert_eq!(m.now(), Duration::from_millis(204));
        assert_eq!(m.stats().unwrap().tokens, 4);
    }

    #[test]
    fn mask_arrives_after_submission() {
        let mut m = mock();
        let s = Step {
            masked: true,
            ..step(&[5], 0, &[0])
        };
        let t = m.submit(&s).unwrap();
        assert!(m.wait(t).is_err(), "マスクを待つ");
        assert!(m.submit(&s).is_err(), "同時に 1 つまで");
        assert!(m.set_mask(t, &[0; 3]).is_err());
        m.set_mask(t, &[1 << 9, 0, 0, 0]).unwrap();
        assert!(m.set_mask(t, &[0; 4]).is_err(), "2 回目は断る");
        assert_eq!(m.wait(t).unwrap().outputs[0].token, 9);
        assert!(m.wait(t).is_err());
    }

    #[test]
    fn bad_steps_are_refused() {
        let mut m = mock();
        for s in [
            step(&[], 0, &[]),
            step(&[0; 9], 0, &[]),
            step(&[1], 1, &[]),
            step(&[100], 0, &[]),
            step(&[1, 2], 0, &[1, 0]),
            step(&[1, 2], 0, &[2]),
            step(&[0; 6], 0, &[0, 1, 2, 3, 4]),
        ] {
            assert!(matches!(m.run(&s), Err(Error::Invalid(_))), "{s:?}");
        }
        let hot = Sampling {
            temperature: f32::NAN,
            ..Sampling::GREEDY
        };
        assert!(
            m.run(&Step {
                sampling: hot,
                ..step(&[1], 0, &[])
            })
            .is_err()
        );
        for p in 0..4 {
            m.run(&step(&[0; 8], p * 8, &[])).unwrap();
        }
        assert!(
            m.run(&step(&[1], 32, &[])).is_err(),
            "コンテキスト長を超える"
        );
    }
}
