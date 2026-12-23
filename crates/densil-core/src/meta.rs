//! モデルファイルに付いているメタデータ。形式(GGUF など)によらない形で持つ。

use crate::error::{Error, Result};
use crate::{pick, tr};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Meta(pub BTreeMap<String, Value>);

impl Meta {
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.0.get(key)
    }

    fn need<T>(&self, key: &str, want: &str, f: impl Fn(&Value) -> Option<T>) -> Result<T> {
        self.opt(key, want, f)?.ok_or_else(|| {
            Error::format(tr!(
                "metadata {key} is missing",
                "メタデータ {key} がありません"
            ))
        })
    }

    fn opt<T>(&self, key: &str, want: &str, f: impl Fn(&Value) -> Option<T>) -> Result<Option<T>> {
        self.get(key)
            .map(|v| {
                f(v).ok_or_else(|| {
                    Error::format(tr!(
                        "metadata {key} must be {want}",
                        "メタデータ {key} は{want}である必要があります"
                    ))
                })
            })
            .transpose()
    }

    pub fn u32(&self, key: &str) -> Result<u32> {
        self.need(
            key,
            pick("a 32-bit unsigned integer", "32 bit の非負整数"),
            as_u32,
        )
    }
    pub fn u32_opt(&self, key: &str) -> Result<Option<u32>> {
        self.opt(
            key,
            pick("a 32-bit unsigned integer", "32 bit の非負整数"),
            as_u32,
        )
    }
    pub fn f32(&self, key: &str) -> Result<f32> {
        self.need(key, pick("a finite number", "有限の数値"), as_f32)
    }
    pub fn f32_opt(&self, key: &str) -> Result<Option<f32>> {
        self.opt(key, pick("a finite number", "有限の数値"), as_f32)
    }
    pub fn bool_opt(&self, key: &str) -> Result<Option<bool>> {
        self.opt(key, pick("true or false", "真偽値"), |v| match v {
            Value::Bool(b) => Some(*b),
            _ => None,
        })
    }
    pub fn str(&self, key: &str) -> Result<&str> {
        match self.get(key) {
            Some(Value::Str(s)) => Ok(s),
            Some(_) => Err(Error::format(tr!(
                "metadata {key} must be a string",
                "メタデータ {key} は文字列である必要があります"
            ))),
            None => Err(Error::format(tr!(
                "metadata {key} is missing",
                "メタデータ {key} がありません"
            ))),
        }
    }
    /// 層ごとの真偽値。1 つの値なら全層に同じ値を使う。
    pub fn bools(&self, key: &str, n: usize) -> Result<Vec<bool>> {
        let v = self.need(
            key,
            pick("an array of true or false", "真偽値の配列"),
            |v| match v {
                Value::Bool(b) => Some(vec![*b; n]),
                Value::Array(a) => a
                    .iter()
                    .map(|v| match v {
                        Value::Bool(b) => Some(*b),
                        _ => None,
                    })
                    .collect(),
                _ => None,
            },
        )?;
        if v.len() != n {
            return Err(Error::format(tr!(
                "metadata {key} has length {}, which does not match the {n} layers",
                "メタデータ {key} の長さが {} で、層数 {n} と一致しません",
                v.len()
            )));
        }
        Ok(v)
    }
    pub fn u32s(&self, key: &str) -> Result<Vec<u32>> {
        self.need(
            key,
            pick("an array of integers", "整数の配列"),
            |v| match v {
                Value::Array(a) => a.iter().map(as_u32).collect(),
                _ => None,
            },
        )
    }
    pub fn strings(&self, key: &str) -> Result<Vec<String>> {
        self.need(
            key,
            pick("an array of strings", "文字列の配列"),
            |v| match v {
                Value::Array(a) => a
                    .iter()
                    .map(|v| match v {
                        Value::Str(s) => Some(s.clone()),
                        _ => None,
                    })
                    .collect(),
                _ => None,
            },
        )
    }
}

fn as_u32(v: &Value) -> Option<u32> {
    match v {
        Value::U64(x) => u32::try_from(*x).ok(),
        Value::I64(x) => u32::try_from(*x).ok(),
        _ => None,
    }
}

fn as_f32(v: &Value) -> Option<f32> {
    let x = match v {
        Value::F64(x) => *x as f32,
        Value::U64(x) => *x as f32,
        Value::I64(x) => *x as f32,
        _ => return None,
    };
    x.is_finite().then_some(x)
}
