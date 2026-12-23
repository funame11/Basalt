//! 群(256 要素)ごとに係数を 1 組だけ持つ INT4 形式。
//!
//! 値 = `scale * code - min_base * min_mul`。公式 INT4 の Q4_K は 8 個の小ブロックがすべて同じ係数を
//! 持つので、繰り返しを省いても値は変わらない。並びは docs/FORMAT.md にある。

use densil_core::tensor::GROUP;
use half::f16;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

pub const CODE_BYTES: usize = GROUP / 2;
const Q4K_BYTES: usize = 144;

/// 1 つのテンソルを 3 つの配列として見たもの。
pub struct Parts<'a> {
    pub codes: &'a [u8],
    /// 群ごとの {scale, min_base}。どちらも f16。
    pub pairs: &'a [u8],
    pub min_mul: &'a [u8],
}

pub fn parts(b: &[u8]) -> Parts<'_> {
    let g = b.len() / 133;
    let (codes, rest) = b.split_at(g * CODE_BYTES);
    let (pairs, min_mul) = rest.split_at(g * 4);
    Parts {
        codes,
        pairs,
        min_mul,
    }
}

/// Q4_K のブロックの 8 組の (scale, min) の 6 bit 係数。
fn multipliers(b: &[u8]) -> ([u8; 8], [u8; 8]) {
    let s = &b[4..16];
    let at = |o: usize, j: usize| {
        if j < 4 {
            s[o + j] & 63
        } else {
            let low = s[8 + j - 4] >> if o == 0 { 0 } else { 4 } & 15;
            low | (s[o + j - 4] >> 2 & 48)
        }
    };
    (
        std::array::from_fn(|j| at(0, j)),
        std::array::from_fn(|j| at(4, j)),
    )
}

fn f16_at(b: &[u8]) -> f16 {
    f16::from_le_bytes([b[0], b[1]])
}

fn unpack(codes: &[u8], coef: impl Fn(usize) -> (f32, f32), out: &mut [f32]) {
    for (c, chunk) in codes.as_chunks::<32>().0.iter().enumerate() {
        for (i, &v) in chunk.iter().enumerate() {
            for (half, q) in [(0, v & 15), (1, v >> 4)] {
                let at = c * 64 + half * 32 + i;
                let (s, m) = coef(at);
                out[at] = s * f32::from(q) - m;
            }
        }
    }
}

/// Q4_K の 1 ブロックを展開する。
pub fn q4k_block(b: &[u8], out: &mut [f32]) {
    let (ls, lm) = multipliers(b);
    let (d, m) = (f16_at(b).to_f32(), f16_at(&b[2..]).to_f32());
    unpack(
        &b[16..Q4K_BYTES],
        |i| (d * f32::from(ls[i / 32]), m * f32::from(lm[i / 32])),
        out,
    );
}

/// `row` 行目を展開する。
pub fn row(b: &[u8], cols: usize, row: usize, out: &mut [f32]) {
    let (p, n) = (parts(b), cols / GROUP);
    for (g, out) in (row * n..).zip(out[..cols].as_chunks_mut::<GROUP>().0) {
        let s = f16_at(&p.pairs[g * 4..]).to_f32();
        let m = f16_at(&p.pairs[g * 4 + 2..]).to_f32() * f32::from(p.min_mul[g]);
        unpack(&p.codes[g * CODE_BYTES..][..CODE_BYTES], |_| (s, m), out);
    }
}

/// Q4_K を可逆に詰め直す。1 つでも表せないブロックがあれば `None` を返すので、元の形式のまま使う。
pub fn from_q4k(src: &[u8]) -> Option<Vec<u8>> {
    let g = src.len() / Q4K_BYTES;
    let mut out = vec![0u8; g * 133];
    let (codes, rest) = out.split_at_mut(g * CODE_BYTES);
    let (pairs, min_mul) = rest.split_at_mut(g * 4);
    let ok = AtomicBool::new(true);
    const STEP: usize = 4096;
    codes
        .par_chunks_mut(STEP * CODE_BYTES)
        .zip(pairs.par_chunks_mut(STEP * 4))
        .zip(min_mul.par_chunks_mut(STEP))
        .zip(src.par_chunks(STEP * Q4K_BYTES))
        .for_each(|(((codes, pairs), mul), src)| {
            for (i, b) in src.as_chunks::<Q4K_BYTES>().0.iter().enumerate() {
                let (ls, lm) = multipliers(b);
                let exact = f16_at(b).to_f32() * f32::from(ls[0]);
                let scale = f16::from_f32(exact);
                if ls.iter().any(|&x| x != ls[0])
                    || lm.iter().any(|&x| x != lm[0])
                    || scale.to_f32().to_bits() != exact.to_bits()
                {
                    ok.store(false, Ordering::Relaxed);
                    return;
                }
                codes[i * CODE_BYTES..][..CODE_BYTES].copy_from_slice(&b[16..]);
                pairs[i * 4..][..2].copy_from_slice(&scale.to_le_bytes());
                pairs[i * 4 + 2..][..2].copy_from_slice(&b[2..4]);
                mul[i] = lm[0];
            }
        });
    ok.into_inner().then_some(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use proptest::prelude::*;

    pub(crate) fn q4k(d: f16, m: f16, ls: [u8; 8], lm: [u8; 8], codes: &[u8]) -> Vec<u8> {
        let mut b = Vec::with_capacity(144);
        b.extend(d.to_le_bytes());
        b.extend(m.to_le_bytes());
        let hi = |l: &[u8; 8], j: usize| l[j] | (l[j + 4] >> 4) << 6;
        b.extend((0..4).map(|j| hi(&ls, j)));
        b.extend((0..4).map(|j| hi(&lm, j)));
        b.extend((4..8).map(|j| (ls[j] & 15) | (lm[j] & 15) << 4));
        b.extend(codes);
        b
    }

    proptest! {
        #[test]
        fn uniform_blocks_keep_every_bit(
            blocks in prop::collection::vec((any::<u16>(), any::<u16>(), 0u8..64, prop::collection::vec(any::<u8>(), 128)), 1..5),
        ) {
            let finite = |x: u16| Some(f16::from_bits(x)).filter(|x| x.is_finite()).unwrap_or(f16::ONE);
            let src: Vec<u8> = blocks.iter().flat_map(|(d, m, l, c)| q4k(finite(*d), finite(*m), [1; 8], [*l; 8], c)).collect();
            let packed = from_q4k(&src).unwrap();
            let cols = blocks.len() * 256;
            let mut got = vec![0f32; cols];
            row(&packed, cols, 0, &mut got);
            for (b, got) in src.chunks(144).zip(got.chunks(256)) {
                let mut want = [0f32; 256];
                q4k_block(b, &mut want);
                prop_assert!(want.iter().zip(got).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }

    #[test]
    fn uneven_blocks_are_left_alone() {
        let one = f16::ONE;
        let ok = q4k(one, one, [1; 8], [5; 8], &[0; 128]);
        assert!(from_q4k(&ok).is_some());
        let mut uneven = [5; 8];
        uneven[6] = 60;
        let bad = q4k(one, one, [1; 8], uneven, &[0; 128]);
        assert!(from_q4k(&[ok, bad].concat()).is_none());
        // 係数の積が f16 で表せない場合も、丸めずに諦める
        let d = f16::from_bits(0x3C01);
        assert!(from_q4k(&q4k(d, one, [63; 8], [1; 8], &[0; 128])).is_none());
        assert!(from_q4k(&q4k(d, one, [2; 8], [1; 8], &[0; 128])).is_some());
    }

    #[test]
    fn multipliers_use_all_six_bits() {
        let ls = [0, 1, 17, 33, 49, 63, 16, 5];
        let lm = [63, 48, 32, 16, 1, 2, 47, 62];
        let b = q4k(f16::ONE, f16::ONE, ls, lm, &[0; 128]);
        assert_eq!(multipliers(&b), (ls, lm));
    }
}
