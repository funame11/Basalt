//! 出力の制約。投機の候補と、本体の抽選の両方に、同じ制約をかける。

use densil_core::Result;
use densil_text::Grammar;

/// 生成したトークンに応じて、次に出してよいトークンを決めるもの。
pub trait Constraint: Send {
    /// 次に `token` を出してよければ進めて `true` を返す。だめなら何も変えない。
    fn push(&mut self, token: u32) -> Result<bool>;
    /// 最後に進めた `n` 個を取り消す。
    fn pop(&mut self, n: usize) -> Result<()>;
    /// 次に出してよいトークンのビット列を書く。1 つ以上を許すこと。
    fn mask(&mut self, out: &mut [u32]) -> Result<()>;
}

impl Constraint for Grammar {
    fn push(&mut self, token: u32) -> Result<bool> {
        Grammar::push(self, token)
    }
    fn pop(&mut self, n: usize) -> Result<()> {
        Grammar::pop(self, n)
    }
    fn mask(&mut self, out: &mut [u32]) -> Result<()> {
        Grammar::mask(self, out)
    }
}

/// リクエストに付いた制約。処理に失敗したら、そのリクエストだけを終える。
#[derive(Default)]
pub struct Rule {
    inner: Option<Box<dyn Constraint>>,
    failed: bool,
}

impl Rule {
    pub fn new(inner: Option<Box<dyn Constraint>>) -> Self {
        Self {
            inner,
            failed: false,
        }
    }
    pub fn is_some(&self) -> bool {
        self.inner.is_some()
    }
    pub fn failed(&self) -> bool {
        self.failed
    }

    /// 失敗を覚えて、代わりの値を返す。
    fn check<T>(&mut self, r: Result<T>, or: T) -> T {
        r.unwrap_or_else(|_| {
            self.failed = true;
            or
        })
    }

    /// 確定したトークンだけ進める。制約に合わなければ `false`。
    pub fn advance(&mut self, token: u32) -> bool {
        let Some(c) = &mut self.inner else {
            return true;
        };
        let r = c.push(token);
        let ok = self.check(r, false);
        self.failed |= !ok;
        ok
    }

    /// `path` だけ進めた所で `f` を呼び、元に戻す。
    fn at<T>(
        &mut self,
        path: &[u32],
        or: T,
        f: impl FnOnce(&mut dyn Constraint) -> Result<T>,
    ) -> T {
        let Some(c) = self.inner.as_deref_mut().filter(|_| !self.failed) else {
            return or;
        };
        let run = || -> Result<Option<T>> {
            for (i, &t) in path.iter().enumerate() {
                if !c.push(t)? {
                    c.pop(i)?;
                    return Ok(None);
                }
            }
            let v = f(c)?;
            c.pop(path.len())?;
            Ok(Some(v))
        };
        match run() {
            Ok(Some(v)) => v,
            Ok(None) | Err(_) => {
                self.failed = true;
                or
            }
        }
    }

    /// `path` の続きとして、各トークンを出してよいか。
    pub fn allowed(&mut self, path: &[u32], tokens: &[u32]) -> Vec<bool> {
        let all = vec![!self.is_some(); tokens.len()];
        self.at(path, all, |c| {
            let one = |&t: &u32| {
                let ok = c.push(t)?;
                c.pop(usize::from(ok))?;
                Ok(ok)
            };
            tokens.iter().map(one).collect()
        })
    }

    /// `path` の次に出してよいトークン。失敗したら、計算を終わらせるためにすべてを許す。
    pub fn mask(&mut self, path: &[u32], out: &mut [u32]) {
        self.at(path, (), |c| c.mask(out));
        if self.failed {
            out.fill(u32::MAX);
        }
    }
}
