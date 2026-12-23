//! 表示する言語。標準は英語で、日本語に切り替えられる。
//!
//! 表示する文は、必ず [`tr!`](crate::tr) か [`pick`] で 2 つの言語を並べて書く。

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

static JAPANESE: AtomicBool = AtomicBool::new(false);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    English,
    Japanese,
}

impl Lang {
    /// `ja`、`ja_JP.UTF-8`、`en-US` のような指定を読む。
    pub fn parse(s: &str) -> Option<Self> {
        let s = s.trim().to_ascii_lowercase();
        match s.split(['-', '_', '.']).next() {
            Some("en" | "english") => Some(Self::English),
            Some("ja" | "japanese") => Some(Self::Japanese),
            _ => None,
        }
    }

    pub fn code(self) -> &'static str {
        match self {
            Self::English => "en",
            Self::Japanese => "ja",
        }
    }
}

/// これから表示する言語を決める。
pub fn set(l: Lang) {
    JAPANESE.store(l == Lang::Japanese, Relaxed);
}

pub fn get() -> Lang {
    match JAPANESE.load(Relaxed) {
        true => Lang::Japanese,
        false => Lang::English,
    }
}

/// いまの言語の文を選ぶ。
pub fn pick(en: &'static str, ja: &'static str) -> &'static str {
    match get() {
        Lang::English => en,
        Lang::Japanese => ja,
    }
}

/// `format!` と同じ引数で、いまの言語の文を作る。書式は英語、日本語の順に並べる。
#[macro_export]
macro_rules! tr {
    ($en:literal, $ja:literal $($rest:tt)*) => {
        match $crate::lang::get() {
            $crate::lang::Lang::English => format!($en $($rest)*),
            $crate::lang::Lang::Japanese => format!($ja $($rest)*),
        }
    };
}

/// [`tr!`](crate::tr) の文を 1 行で表示する。
#[macro_export]
macro_rules! say {
    ($($t:tt)*) => { println!("{}", $crate::tr!($($t)*)) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn languages_are_recognized() {
        for s in ["ja", "JA", " ja_JP.UTF-8\n", "ja-JP", "japanese"] {
            assert_eq!(Lang::parse(s), Some(Lang::Japanese), "{s}");
        }
        assert_eq!(Lang::parse("en_US"), Some(Lang::English));
        assert!(["", "fr", "jav"].iter().all(|s| Lang::parse(s).is_none()));
    }

    #[test]
    fn english_is_the_default() {
        assert_eq!(pick("yes", "はい"), "yes");
        assert_eq!(tr!("{} left", "残り {}", 3), "3 left");
    }
}
