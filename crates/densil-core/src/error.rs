use std::fmt;

pub type Result<T, E = Error> = std::result::Result<T, E>;

/// メモリ不足で計画を立てられないときの、必要量と不足量。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shortage {
    /// 不足しているもの(例: "VRAM")。
    pub what: &'static str,
    pub required: u64,
    pub available: u64,
}

impl Shortage {
    pub fn missing(&self) -> u64 {
        self.required.saturating_sub(self.available)
    }
}

impl fmt::Display for Shortage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mib = |b: u64| b.div_ceil(1 << 20);
        write!(
            f,
            "{} が足りません: 必要 {} MiB、利用可能 {} MiB、不足 {} MiB",
            self.what,
            mib(self.required),
            self.available >> 20,
            mib(self.missing())
        )
    }
}

#[derive(Debug)]
pub enum Error {
    Io {
        what: String,
        source: std::io::Error,
    },
    /// ファイルが壊れている、または形式に反している。
    Format(String),
    /// 正しい入力だが、Densil が対応していない。
    Unsupported(String),
    Shortage(Vec<Shortage>),
    /// 計算エンジンが返したエラー。
    Engine(String),
    /// 呼び出し側の指定が誤っている。
    Invalid(String),
    /// 呼び出し側が途中で取り消した。
    Cancelled,
}

impl Error {
    pub fn io(what: impl fmt::Display, source: std::io::Error) -> Self {
        Self::Io {
            what: what.to_string(),
            source,
        }
    }
    pub fn format(m: impl Into<String>) -> Self {
        Self::Format(m.into())
    }
    pub fn unsupported(m: impl Into<String>) -> Self {
        Self::Unsupported(m.into())
    }
    pub fn invalid(m: impl Into<String>) -> Self {
        Self::Invalid(m.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { what, source } => write!(f, "{what}: {source}"),
            Self::Format(m) => write!(f, "ファイルの内容が不正です: {m}"),
            Self::Unsupported(m) => write!(f, "未対応です: {m}"),
            Self::Shortage(s) => {
                for (i, s) in s.iter().enumerate() {
                    if i > 0 {
                        f.write_str("\n")?;
                    }
                    s.fmt(f)?;
                }
                Ok(())
            }
            Self::Engine(m) => write!(f, "計算エンジンのエラー: {m}"),
            Self::Invalid(m) => write!(f, "指定が不正です: {m}"),
            Self::Cancelled => f.write_str("取り消されました"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}
