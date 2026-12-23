//! ggml の Q4_K / Q6_K への量子化。
//!
//! `make_qx_quants`、`make_qkx2_quants`、`quantize_row_q4_K_ref`、`quantize_row_q6_K_ref`
//! (llama.cpp a902b6a89 の ggml/src/ggml-quants.c)を Rust に移したもの。
//!
//! MIT License, Copyright (c) 2023-2026 The ggml authors。全文は THIRD_PARTY.md にある。

use densil_core::tensor::GROUP;
use densil_core::{Encoding, Error, Result, pick, tr};
use half::{bf16, f16};
use rayon::prelude::*;

const EPS: f32 = 1e-15;

/// 最近接偶数への丸め。|x| が 2^22 未満の場合だけ正しい。
///
/// `round_ties_even` は、SSE4.1 を前提にしないビルドでは関数の呼び出しになり、数倍遅い。
#[inline(always)]
fn round(x: f32) -> i32 {
    ((x + 12_582_912.0).to_bits() & 0x007F_FFFF) as i32 - 0x0040_0000
}

/// 同じ計算を、使える CPU では AVX2 で行う。積和をまとめる命令は使わないので、結果は変わらない。
macro_rules! with_avx2 {
    ($name:ident, $wide:ident, $body:ident) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        fn $wide(x: &[f32], out: &mut [u8]) {
            $body(x, out);
        }
        fn $name(x: &[f32], out: &mut [u8]) {
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 が使えることを、直前に確かめた。
                return unsafe { $wide(x, out) };
            }
            $body(x, out);
        }
    };
}
with_avx2!(q4k, q4k_avx2, q4k_body);
with_avx2!(q6k, q6k_avx2, q6k_body);

/// 利用者が指定した量子化の名前を読む。4 bit 未満は受け付けない。
pub fn parse_target(name: &str) -> Result<Encoding> {
    match name.to_ascii_lowercase().as_str() {
        "q4_k" | "q4_k_m" | "q4" => Ok(Encoding::Q4K),
        "q6_k" | "q6" => Ok(Encoding::Q6K),
        s if s.contains(['1', '2', '3']) && s.contains('q') => Err(Error::invalid(tr!(
            "{name} is below 4 bits. Densil needs at least 4 bits (use q4_k or q6_k)",
            "{name} は 4 bit 未満です。Densil の下限は 4 bit です(q4_k か q6_k を指定してください)"
        ))),
        _ => Err(Error::invalid(tr!(
            "cannot quantize to {name} (use q4_k or q6_k)",
            "量子化 {name} は使えません(q4_k か q6_k を指定してください)"
        ))),
    }
}

/// 256 要素を 1 ブロックにする関数。
type Block = fn(&[f32], &mut [u8]);

pub fn quantize(x: &[f32], to: Encoding) -> Result<Vec<u8>> {
    if !x.len().is_multiple_of(GROUP) {
        return Err(Error::unsupported(pick(
            "quantizing rows whose length is not a multiple of 256",
            "256 の倍数でない行の量子化",
        )));
    }
    if x.par_iter().any(|v| !v.is_finite()) {
        return Err(Error::format(pick(
            "the weights contain NaN or infinity",
            "重みに NaN または無限大が含まれています",
        )));
    }
    let (size, f): (usize, Block) = match to {
        Encoding::Q4K => (144, q4k),
        Encoding::Q6K => (210, q6k),
        e => {
            return Err(Error::invalid(tr!(
                "quantizing to {}",
                "{} への量子化はできません",
                e.name()
            )));
        }
    };
    let mut out = vec![0u8; x.len() / GROUP * size];
    out.par_chunks_exact_mut(size)
        .zip(x.par_chunks_exact(GROUP))
        .for_each(|(o, x)| f(x, o));
    Ok(out)
}

/// 行ごとに続くデータを、f32 に戻す。
pub fn decode(b: &[u8], from: Encoding, cols: usize, out: &mut [f32]) -> Result<()> {
    let row: fn(&[u8], &mut [f32]) = match from {
        Encoding::F32 => |b, o| {
            for (b, o) in b.as_chunks().0.iter().zip(o) {
                *o = f32::from_le_bytes(*b);
            }
        },
        Encoding::F16 => |b, o| {
            for (b, o) in b.as_chunks().0.iter().zip(o) {
                *o = f16::from_le_bytes(*b).to_f32();
            }
        },
        Encoding::Bf16 => |b, o| {
            for (b, o) in b.as_chunks().0.iter().zip(o) {
                *o = bf16::from_le_bytes(*b).to_f32();
            }
        },
        // 32 要素ごとに、係数(f16)と 8 ビットの整数
        Encoding::Q80 => |b, o| {
            for (b, o) in b.as_chunks::<34>().0.iter().zip(o.as_chunks_mut::<32>().0) {
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                for (o, &q) in o.iter_mut().zip(&b[2..]) {
                    *o = d * f32::from(q as i8);
                }
            }
        },
        Encoding::Q4K => |b, o| {
            for (b, o) in b
                .as_chunks::<144>()
                .0
                .iter()
                .zip(o.as_chunks_mut::<GROUP>().0)
            {
                crate::int4::q4k_block(b, o);
            }
        },
        Encoding::Q6K => |b, o| {
            for (b, o) in b
                .as_chunks::<210>()
                .0
                .iter()
                .zip(o.as_chunks_mut::<GROUP>().0)
            {
                q6k_block(b, o);
            }
        },
        e @ Encoding::Int4Group => {
            return Err(Error::unsupported(tr!(
                "converting from {}",
                "{} からの変換",
                e.name()
            )));
        }
    };
    let each = from.bytes(1, cols).filter(|&n| n > 0);
    let each = each.ok_or_else(|| {
        Error::format(tr!(
            "row length {cols} in {}",
            "{} の行の長さ {cols}",
            from.name()
        ))
    })?;
    b.par_chunks_exact(each)
        .zip(out.par_chunks_exact_mut(cols))
        .for_each(|(b, o)| row(b, o));
    Ok(())
}

/// 指定した形式で書く。量子化しない形式も扱う。
pub fn encode(x: &[f32], to: Encoding) -> Result<Vec<u8>> {
    match to {
        Encoding::F32 => Ok(x.iter().flat_map(|v| v.to_le_bytes()).collect()),
        Encoding::Bf16 => {
            let half = |v: &f32| bf16::from_f32(*v).to_le_bytes();
            Ok(x.iter().flat_map(half).collect())
        }
        _ => quantize(x, to),
    }
}

/// 重み付き最小二乗で (scale, -min) を求める。
#[inline(always)]
fn fit_offset(x: &[f32], w: &[f32]) -> (f32, f32) {
    const N: f32 = 15.0;
    let (mut min, mut max) = (x[0], x[0]);
    let (mut sum_w, mut sum_x) = (w[0], w[0] * x[0]);
    for (&x, &w) in x.iter().zip(w).skip(1) {
        min = min.min(x);
        max = max.max(x);
        sum_w += w;
        sum_x += w * x;
    }
    min = min.min(0.0);
    if max == min {
        return (0.0, -min);
    }
    let level = |v: f32| round(v).clamp(0, 15) as f32;
    let error = |scale: f32, min: f32, l: &[f32]| {
        let mut e = 0.0;
        for ((&x, &w), &l) in x.iter().zip(w).zip(l) {
            let d = scale * l + min - x;
            e += w * (d * d);
        }
        e
    };
    let iscale = N / (max - min);
    let mut scale = 1.0 / iscale;
    let mut l = [0f32; 32];
    let base = min;
    for (l, &x) in l.iter_mut().zip(x) {
        *l = level(iscale * (x - base));
    }
    let mut best = error(scale, min, &l);
    for step in 0..=20 {
        let iscale = (-1.0 + 0.1 * step as f32 + N) / (max - min);
        let (mut sl, mut sl2, mut sxl) = (0.0, 0.0, 0.0);
        for ((l, &x), &w) in l.iter_mut().zip(x).zip(w) {
            *l = level(iscale * (x - min));
            sl += w * *l;
            sl2 += w * *l * *l;
            sxl += w * *l * x;
        }
        let det = sum_w * sl2 - sl * sl;
        if det > 0.0 {
            let mut s = (sum_w * sxl - sum_x * sl) / det;
            let mut m = (sl2 * sum_x - sl * sxl) / det;
            if m > 0.0 {
                m = 0.0;
                s = sxl / sl2;
            }
            let e = error(s, m, &l);
            if e < best {
                (best, scale, min) = (e, s, m);
            }
        }
    }
    (scale, -min)
}

#[inline(always)]
fn q4k_body(x: &[f32], out: &mut [u8]) {
    let (mut scales, mut mins) = ([0f32; 8], [0f32; 8]);
    for (j, x) in x.as_chunks::<32>().0.iter().enumerate() {
        let mut sum = 0.0;
        for v in x {
            sum += v * v;
        }
        let av = (sum / 32.0).sqrt();
        let w: [f32; 32] = std::array::from_fn(|i| av + x[i].abs());
        (scales[j], mins[j]) = fit_offset(x, &w);
    }
    let top = |v: &[f32; 8]| v.iter().fold(0f32, |a, &b| a.max(b));
    let (max_s, max_m) = (top(&scales), top(&mins));
    let inv = |m: f32| if m > 0.0 { 63.0 / m } else { 0.0 };
    let six = |v: &[f32; 8], m: f32| v.map(|x| (round(inv(m) * x) as u8).min(63));
    let (ls, lm) = (six(&scales, max_s), six(&mins, max_m));
    let (d, dm) = (f16::from_f32(max_s / 63.0), f16::from_f32(max_m / 63.0));
    out[..2].copy_from_slice(&d.to_le_bytes());
    out[2..4].copy_from_slice(&dm.to_le_bytes());
    for j in 0..4 {
        out[4 + j] = ls[j] | (ls[j + 4] >> 4) << 6;
        out[8 + j] = lm[j] | (lm[j + 4] >> 4) << 6;
        out[12 + j] = (ls[j + 4] & 15) | (lm[j + 4] & 15) << 4;
    }
    let mut l = [0u8; GROUP];
    for (j, (l, x)) in l
        .as_chunks_mut::<32>()
        .0
        .iter_mut()
        .zip(x.as_chunks::<32>().0)
        .enumerate()
    {
        let d = d.to_f32() * f32::from(ls[j]);
        if d == 0.0 {
            continue;
        }
        let dm = dm.to_f32() * f32::from(lm[j]);
        for (l, &x) in l.iter_mut().zip(x) {
            *l = round((x + dm) / d).clamp(0, 15) as u8;
        }
    }
    for (o, l) in out[16..]
        .as_chunks_mut::<32>()
        .0
        .iter_mut()
        .zip(l.as_chunks::<64>().0)
    {
        for i in 0..32 {
            o[i] = l[i] | l[i + 32] << 4;
        }
    }
}

/// 対称な 6 bit の係数を求める(ggml の rmse_type = 1)。
#[inline(always)]
fn fit_symmetric(x: &[f32]) -> f32 {
    const N: f32 = 32.0;
    let max = x
        .iter()
        .fold(0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
    if max.abs() < EPS {
        return 0.0;
    }
    let sums = |iscale: f32| {
        let (mut lx, mut l2) = (0f32, 0f32);
        for &x in x {
            let l = round(iscale * x).clamp(-32, 31) as f32;
            let w = x * x;
            lx += w * x * l;
            l2 += w * l * l;
        }
        (lx, l2)
    };
    let (lx, l2) = sums(-N / max);
    let mut scale = if l2 != 0.0 { lx / l2 } else { 0.0 };
    let mut best = scale * lx;
    for is in (-9..=9).filter(|&i| i != 0) {
        let (lx, l2) = sums(-(N + 0.1 * is as f32) / max);
        if l2 > 0.0 && lx * lx > best * l2 {
            scale = lx / l2;
            best = scale * lx;
        }
    }
    scale
}

/// 並び: 下位 4 bit [128]、上位 2 bit [64]、係数 [16]、d(f16)。
#[inline(always)]
fn q6k_body(x: &[f32], out: &mut [u8]) {
    let mut scales = [0f32; 16];
    for (s, x) in scales.iter_mut().zip(x.as_chunks::<16>().0) {
        *s = fit_symmetric(x);
    }
    let max = scales
        .iter()
        .fold(0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
    if max.abs() < EPS {
        return; // 出力は 0 で初期化されている
    }
    let iscale = -128.0 / max;
    let d = f16::from_f32(1.0 / iscale);
    let mut l = [0u8; GROUP];
    for j in 0..16 {
        let q = round(iscale * scales[j]).min(127) as i8;
        out[192 + j] = q as u8;
        let d = d.to_f32() * f32::from(q);
        for i in j * 16..(j + 1) * 16 {
            // d = 0 のとき、ggml は 0 付近を表す値ではなく直前の仮の値を残す。ここでは 0 にする
            l[i] = if d == 0.0 {
                32
            } else {
                (round(x[i] / d).clamp(-32, 31) + 32) as u8
            };
        }
    }
    let (low, rest) = out.split_at_mut(128);
    for (c, l) in l.as_chunks::<128>().0.iter().enumerate() {
        for i in 0..32 {
            low[c * 64 + i] = (l[i] & 15) | (l[i + 64] & 15) << 4;
            low[c * 64 + 32 + i] = (l[i + 32] & 15) | (l[i + 96] & 15) << 4;
            rest[c * 32 + i] =
                l[i] >> 4 | (l[i + 32] >> 4) << 2 | (l[i + 64] >> 4) << 4 | (l[i + 96] >> 4) << 6;
        }
    }
    out[208..].copy_from_slice(&d.to_le_bytes());
}

/// Q6_K の 1 ブロックを展開する。
pub fn q6k_block(b: &[u8], out: &mut [f32]) {
    let d = f16::from_le_bytes([b[208], b[209]]).to_f32();
    for (i, o) in out[..GROUP].iter_mut().enumerate() {
        let (c, r) = (i / 128, i % 128);
        let low = b[c * 64 + r % 64] >> (r / 64 * 4) & 15;
        let high = b[128 + c * 32 + r % 32] >> (r / 32 * 2) & 3;
        let q = i32::from(low | high << 4) - 32;
        *o = d * f32::from(b[192 + i / 16] as i8) * q as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// tools/fixtures/ggml_quant.py と同じ入力を作る。
    fn input(n: usize) -> Vec<f32> {
        let mut s = 12345u32;
        (0..n)
            .map(|i| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                let u = (s >> 8) as f32 / (1 << 24) as f32 - 0.5;
                u * u * u * (1.0 + (i / 256 % 7) as f32)
            })
            .collect()
    }

    fn check(to: Encoding, reference: &str) {
        let x = input(64 * GROUP);
        let ours = quantize(&x, to).unwrap();
        assert_eq!(blake3::hash(&ours).to_hex().as_str(), reference);
    }

    /// 期待値は、公式ビルドの ggml-base.dll(b13525)の出力。
    #[test]
    fn matches_ggml_bit_for_bit() {
        check(
            Encoding::Q4K,
            "01aae7120e4a666b4aba072999294ada8993e5deb972a9ff90b0c145de873cdf",
        );
        check(
            Encoding::Q6K,
            "1e8946cda502cae70518c45c723ca094f4470e74bbf2c411314ef94ce47e4507",
        );
    }

    #[test]
    fn error_is_small_and_q6_is_better() {
        let x = input(16 * GROUP);
        let rms = |to, size: usize, f: fn(&[u8], &mut [f32])| {
            let q = quantize(&x, to).unwrap();
            let mut y = vec![0f32; x.len()];
            for (b, y) in q.chunks(size).zip(y.chunks_mut(GROUP)) {
                f(b, y);
            }
            let sq = |v: f32| f64::from(v) * f64::from(v);
            let e: f64 = x.iter().zip(&y).map(|(a, b)| sq(a - b)).sum();
            (e / x.iter().map(|&a| sq(a)).sum::<f64>()).sqrt()
        };
        let q4 = rms(Encoding::Q4K, 144, crate::int4::q4k_block);
        let q6 = rms(Encoding::Q6K, 210, q6k_block);
        assert!(q4 < 0.12 && q6 < q4 / 2.5, "{q4} {q6}");
    }

    #[test]
    fn decodes_every_source_format() {
        let x = input(4 * GROUP);
        let back = |b: &[u8], from| {
            let mut y = vec![0f32; x.len()];
            decode(b, from, 2 * GROUP, &mut y).unwrap();
            y
        };
        assert_eq!(back(&encode(&x, Encoding::F32).unwrap(), Encoding::F32), x);
        let y = back(&encode(&x, Encoding::Bf16).unwrap(), Encoding::Bf16);
        assert!(
            x.iter()
                .zip(&y)
                .all(|(a, b)| (a - b).abs() <= a.abs() / 256.0)
        );
        for (e, limit) in [(Encoding::Q4K, 0.05), (Encoding::Q6K, 0.02)] {
            let y = back(&quantize(&x, e).unwrap(), e);
            assert!(x.iter().zip(&y).all(|(a, b)| (a - b).abs() < limit));
        }
        let q8: Vec<u8> = (0..8 * 4)
            .flat_map(|i| {
                let mut b = f16::from_f32(i as f32).to_le_bytes().to_vec();
                b.extend((0..32i8).map(|j| (j - 16) as u8));
                b
            })
            .collect();
        let y = back(&q8, Encoding::Q80);
        assert_eq!((y[0], y[33], y[3 * 32 + 31]), (0.0, -15.0, 45.0));
        assert!(decode(&q8, Encoding::Q80, 33, &mut [0.0; 33]).is_err());
    }

    #[test]
    fn zeros_and_bad_values() {
        for (to, size) in [(Encoding::Q4K, 144), (Encoding::Q6K, 210)] {
            assert_eq!(quantize(&[0.0; 256], to).unwrap().len(), size);
        }
        let mut x = [0.0; 256];
        x[3] = f32::NAN;
        assert!(quantize(&x, Encoding::Q4K).is_err());
        assert!(quantize(&x[..100], Encoding::Q4K).is_err());
        assert!(quantize(&[0.0; 256], Encoding::F32).is_err());
    }

    #[test]
    fn four_bits_is_the_floor() {
        assert_eq!(parse_target("Q4_K").unwrap(), Encoding::Q4K);
        assert_eq!(parse_target("q6_k").unwrap(), Encoding::Q6K);
        for bad in ["q3_k", "Q2_K", "iq3_xxs", "tq1_0", "q8_0", ""] {
            assert!(matches!(parse_target(bad), Err(Error::Invalid(_))), "{bad}");
        }
    }
}
