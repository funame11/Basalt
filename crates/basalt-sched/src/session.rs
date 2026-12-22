//! 単一リクエストの生成。

use basalt_core::{Error, Result};
use basalt_engine::{Backend, Output, Sampling, Step};
use std::ops::ControlFlow;

#[derive(Debug, Clone, PartialEq)]
pub struct Params {
    pub max_tokens: u32,
    pub sampling: Sampling,
    /// 出たら生成を終えるトークン。
    pub stops: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    /// 終わりを示すトークンが出た。
    Token,
    MaxTokens,
    /// コンテキスト長に達した。
    Context,
    /// 呼び出し側が止めた。
    Caller,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Summary {
    /// 新しく計算した入力の長さ。前回と共通の先頭部分は含まない。
    pub prefilled: u32,
    /// 終わりを示すトークンを含む。
    pub generated: u32,
    pub stop: Stop,
}

/// 1 つの会話。計算済みのトークン列を覚え、次の入力と共通する先頭部分を使い回す。
#[derive(Default)]
pub struct Session {
    /// 計算エンジンの KV に入っているトークン列。
    done: Vec<u32>,
}

impl Session {
    pub fn new() -> Self {
        Self::default()
    }

    /// `prompt` の続きを生成する。`on_token` には選ばれたトークンを 1 つずつ渡す。
    pub fn generate(
        &mut self,
        b: &mut dyn Backend,
        prompt: &[u32],
        p: &Params,
        on_token: &mut dyn FnMut(Output) -> ControlFlow<()>,
    ) -> Result<Summary> {
        let l = b.limits();
        if prompt.is_empty() {
            return Err(Error::invalid("空の入力"));
        }
        if prompt.len() >= l.context as usize {
            return Err(Error::invalid(format!(
                "入力 {} トークンが、コンテキスト長 {} に収まりません",
                prompt.len(),
                l.context
            )));
        }
        // 最後の 1 トークンは、次を予測するために必ず計算する
        let common = self
            .done
            .iter()
            .zip(&prompt[..prompt.len() - 1])
            .take_while(|(a, b)| a == b)
            .count() as u32;
        let start = if l.can_rewind(self.done.len() as u32, common) {
            common
        } else {
            0
        };
        self.done.truncate(start as usize);

        let mut last = None;
        for chunk in prompt[start as usize..].chunks(l.max_batch as usize) {
            let end = self.done.len() + chunk.len() == prompt.len();
            let at = [chunk.len() as u32 - 1];
            last = self.step(b, chunk, if end { &at } else { &[] }, p.sampling)?;
        }
        let mut s = Summary {
            prefilled: prompt.len() as u32 - start,
            generated: 0,
            stop: Stop::MaxTokens,
        };
        while s.generated < p.max_tokens {
            let o = last.ok_or_else(|| Error::Engine("出力がありません".into()))?;
            s.generated += 1;
            let flow = on_token(o);
            if p.stops.contains(&o.token) {
                s.stop = Stop::Token;
                break;
            }
            if flow.is_break() {
                s.stop = Stop::Caller;
                break;
            }
            if s.generated == p.max_tokens {
                break;
            }
            if self.done.len() == l.context as usize {
                s.stop = Stop::Context;
                break;
            }
            last = self.step(b, &[o.token], &[0], p.sampling)?;
        }
        Ok(s)
    }

    fn step(
        &mut self,
        b: &mut dyn Backend,
        tokens: &[u32],
        outputs: &[u32],
        sampling: Sampling,
    ) -> Result<Option<Output>> {
        let r = b.run(&Step {
            tokens,
            position: self.done.len() as u32,
            outputs,
            sampling,
            masked: false,
            logits: false,
        });
        match r {
            Ok(r) => {
                self.done.extend(tokens);
                Ok(r.outputs.last().copied())
            }
            Err(e) => {
                // 途中まで書かれた KV は使わない
                self.done.clear();
                Err(e)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use basalt_engine::{Limits, MockBackend};
    use basalt_plan::{Calibration, Sizes};
    use std::time::Duration;

    /// 直前のトークン + 1 を出し、コストモデルの時間だけ仮想の時計を進める。
    fn mock(context: u32) -> MockBackend {
        let l = Limits {
            vocab: 1000,
            context,
            max_batch: 8,
            max_outputs: 1,
            window: 16,
        };
        let s = Sizes {
            n_layer: 52,
            ffn_layer: 207_000_000,
            attn_layer: 44_000_000,
            head: 699_000_000,
            embedding: 699_000_000,
            draft: 0,
            kv: 200_000_000,
            work: 60_000_000,
        };
        let b = basalt_plan::Budget {
            vram: 7_000_000_000,
            ram: 20_000_000_000,
        };
        let cal = Calibration::default();
        let p = basalt_plan::plan(&s, b, basalt_plan::Request::default(), &cal).unwrap();
        let clock = move |n: u32| {
            let gpu = p.layers.len() as u32 - p.count(basalt_plan::Place::Ram);
            let t = cal
                .predict(p.ram.shared, p.ram.pinned, gpu, n.into())
                .unwrap();
            Duration::from_secs_f64(t.step_s)
        };
        MockBackend::new(l, Box::new(|h| h[h.len() - 1] + 1), Box::new(clock))
    }

    fn params(max_tokens: u32) -> Params {
        Params {
            max_tokens,
            sampling: Sampling::GREEDY,
            stops: vec![50],
        }
    }

    fn run(s: &mut Session, b: &mut MockBackend, prompt: &[u32], n: u32) -> (Vec<u32>, Summary) {
        let mut out = Vec::new();
        let sum = s
            .generate(b, prompt, &params(n), &mut |o| {
                out.push(o.token);
                ControlFlow::Continue(())
            })
            .unwrap();
        (out, sum)
    }

    #[test]
    fn simulated_generation_in_virtual_time() {
        let (mut s, mut b) = (Session::new(), mock(4096));
        let prompt: Vec<u32> = (0..20).collect();
        let (out, sum) = run(&mut s, &mut b, &prompt, 5);
        assert_eq!(out, [20, 21, 22, 23, 24]);
        assert_eq!((sum.prefilled, sum.stop), (20, Stop::MaxTokens));
        // 入力 20 トークンを 3 回、残り 4 回は 1 トークンずつ。どれも 0.1〜0.4 秒の範囲になる
        let (steps, t) = (b.stats().unwrap().steps, b.now().as_secs_f64());
        assert_eq!(steps, 7);
        assert!((0.7..2.8).contains(&t), "{t}");
    }

    #[test]
    fn stops_on_token_context_and_request() {
        let (mut s, mut b) = (Session::new(), mock(24));
        let (out, sum) = run(&mut s, &mut b, &[48], 100);
        assert_eq!((out, sum.stop), (vec![49, 50], Stop::Token));
        let (out, sum) = run(&mut s, &mut b, &[1; 22], 100);
        assert_eq!((out.len(), sum.stop), (3, Stop::Context));
        let r = s.generate(&mut b, &[1], &params(9), &mut |_| ControlFlow::Break(()));
        assert_eq!(r.unwrap().stop, Stop::Caller);
        assert!(
            s.generate(
                &mut b,
                &[1; 24],
                &params(1),
                &mut |_| ControlFlow::Continue(())
            )
            .is_err()
        );
        assert!(
            s.generate(&mut b, &[], &params(1), &mut |_| ControlFlow::Continue(()))
                .is_err()
        );
    }

    #[test]
    fn reuses_the_common_prefix_when_it_is_still_there() {
        let (mut s, mut b) = (Session::new(), mock(4096));
        run(&mut s, &mut b, &[1, 2, 3], 3); // KV には 1 2 3 4 5
        let (out, sum) = run(&mut s, &mut b, &[1, 2, 3, 4, 9, 9], 1);
        assert_eq!((out, sum.prefilled), (vec![10], 2));
        // 同じ入力でも、最後の 1 トークンは計算する
        assert_eq!(run(&mut s, &mut b, &[1, 2, 3, 4, 9, 9], 1).1.prefilled, 1);
        // 循環バッファが一周したあとは、大きく戻れない
        run(&mut s, &mut b, &[7; 40], 1);
        let mut back = vec![7; 20];
        back.push(1);
        assert_eq!(run(&mut s, &mut b, &back, 1).1.prefilled, 21);
    }
}
