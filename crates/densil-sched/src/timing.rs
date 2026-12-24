//! 1 ステップの時間の見積もり。コストモデルの予測を、実測で直し続ける。

#[derive(Debug, Clone)]
pub struct StepTimes {
    /// T = 1 から順に、コストモデルが予測した秒数。
    model: Vec<f64>,
    /// 全体の遅れ。発熱などで変わる。
    scale: f64,
    /// T ごとの癖。
    bias: Vec<f64>,
    /// 1 系列分のドラフトにかかる秒数。
    draft: f64,
    /// 最初の [`EARLY`] ステップの、トークン数、見込みの秒数、実測の秒数。
    pub early: Vec<(usize, f64, f64)>,
}

/// 起動した直後と見なすステップの数。
const EARLY: usize = 20;

impl StepTimes {
    pub fn new(model: Vec<f64>, draft: f64) -> Self {
        assert!(!model.is_empty());
        Self {
            bias: vec![1.0; model.len()],
            model,
            scale: 1.0,
            draft,
            early: Vec::new(),
        }
    }

    /// 配置が変わったとき、予測だけを差し替える。
    pub fn replace(&mut self, model: Vec<f64>) {
        assert_eq!(model.len(), self.model.len());
        self.model = model;
    }

    pub fn max_tokens(&self) -> usize {
        self.model.len()
    }

    /// T トークンのステップの秒数。
    pub fn step(&self, t: usize) -> f64 {
        let i = t.clamp(1, self.model.len()) - 1;
        self.model[i] * self.scale * self.bias[i]
    }

    pub fn draft(&self, sequences: usize) -> f64 {
        self.draft * sequences as f64
    }

    /// `usual` でなければ、担当を変えた手間が混ざっているので、見込みを直すのには使わない。
    pub fn observe_step(&mut self, t: usize, seconds: f64, usual: bool) {
        let i = t.clamp(1, self.model.len()) - 1;
        if self.early.len() < EARLY {
            self.early.push((t, self.step(t), seconds));
        }
        if !usual {
            return;
        }
        // 他のアプリなどによる一時的な遅れに引きずられないよう、1 回の影響を抑える
        let r = (seconds / self.step(t)).clamp(0.5, 2.0);
        self.scale *= r.powf(0.1);
        self.bias[i] *= r.powf(0.2);
        // 測っていない T の癖は、近い T の癖へ少しずつ寄せる。そうしないと、一度遅いと見なした T を
        // 選ばなくなり、誤りが残り続ける
        let here = self.bias[i];
        for (j, b) in self.bias.iter_mut().enumerate() {
            let far = ((j + 1) as f64 / (i + 1) as f64).log2().abs();
            *b *= (here / *b).powf(0.1 * (-4.0 * far).exp());
        }
    }

    pub fn observe_draft(&mut self, sequences: usize, seconds: f64) {
        if sequences > 0 {
            let each = seconds / sequences as f64;
            self.draft += 0.2 * (each.min(4.0 * self.draft + 1e-3) - self.draft);
        }
    }

    /// 1 つずつ出すドラフターで、`depth` 個先まで求めた時間。
    pub fn observe_round(&mut self, depth: usize, seconds: f64) {
        let each = seconds / depth.max(1) as f64;
        self.draft += 0.2 * (each.min(4.0 * self.draft + 1e-3) - self.draft);
    }

    /// 1 つずつ出すドラフターで、もう 1 つ先を求めて計算する時間。`sequences` 個のうち 1 つの分。
    pub fn deeper(&self, sequences: usize) -> f64 {
        let n = sequences.min(self.model.len() / 8).max(1);
        self.draft / n as f64 + (self.step(8 * n) - self.step(4 * n)).max(0.0) / (4 * n) as f64
    }

    /// `limit` 秒に収まる最大のトークン数。1 つも収まらなければ 0。
    pub fn largest(&self, limit: f64) -> usize {
        (1..=self.model.len())
            .take_while(|&t| self.step(t) <= limit)
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_the_machine() {
        // 実際は、全体に 3 割遅く、T = 8 だけさらに 2 割遅い
        let model: Vec<f64> = (1..=16).map(|t| 0.1 + 0.01 * f64::from(t)).collect();
        let truth = |t: usize| model[t - 1] * 1.3 * if t == 8 { 1.2 } else { 1.0 };
        let mut s = StepTimes::new(model.clone(), 0.01);
        for i in 0..200 {
            let t = [2, 4, 8, 12][i % 4];
            s.observe_step(t, truth(t), true);
            s.observe_draft(2, 0.05);
        }
        for t in [2, 4, 8, 12] {
            assert!((s.step(t) / truth(t) - 1.0).abs() < 0.03, "T = {t}");
        }
        assert!((s.step(3) / truth(3) - 1.0).abs() < 0.1, "測っていない T");
        assert!((s.draft(2) - 0.05).abs() < 1e-3);
        assert_eq!(s.largest(0.0), 0);
        let n = s.largest(0.2);
        assert!(s.step(n) <= 0.2 && s.step(n + 1) > 0.2);
        // T = 7 だけを測り続けても、一時的に遅かった T = 8 の見積もりは戻ってくる
        let mut s = StepTimes::new(model.clone(), 0.01);
        (0..5).for_each(|_| s.observe_step(8, model[7] * 1.3, true));
        let ratio = |s: &StepTimes| s.step(8) / s.step(7) / (model[7] / model[6]);
        assert!(ratio(&s) > 1.05);
        (0..60).for_each(|_| s.observe_step(7, model[6], true));
        assert!((ratio(&s) - 1.0).abs() < 0.02);
        let before = s.step(4);
        s.observe_step(4, 100.0, true);
        assert!(s.step(4) < before * 1.3, "1 回の異常値では大きく変えない");
    }
}
