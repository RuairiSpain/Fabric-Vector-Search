//! Scoring a query against stored codes, over one or more contiguous row ranges
//! (the probed IVF lists). All scores are "higher is closer":
//! * float codecs and int8: inner product with the decoded vector (cosine on unit vectors)
//! * binary: d - 2 * hamming(query_bits, code_bits) (agreement count, rescaled)
//!
//! Output is the concatenation of the scores of every range, in range order.

use crate::codec::binary_width;
use crate::{check_ranges, dot, rows_of, FvxError, Result};
use half::{bf16, f16};
use rayon::prelude::*;

fn score_ranges<F>(n: usize, ranges: &[(usize, usize)], f: F) -> Result<Vec<f32>>
where
    F: Fn(usize) -> f32 + Sync,
{
    let total = check_ranges(ranges, n)?;
    let mut out = vec![0f32; total];
    let mut o = 0usize;
    for &(s, e) in ranges {
        out[o..o + (e - s)]
            .par_iter_mut()
            .enumerate()
            .with_min_len(512)
            .for_each(|(i, v)| *v = f(s + i));
        o += e - s;
    }
    Ok(out)
}

fn check_query(q: &[f32], d: usize) -> Result<()> {
    if q.len() != d {
        return Err(FvxError::Shape(format!(
            "query has {} dims, codes have {d}",
            q.len()
        )));
    }
    Ok(())
}

pub fn score_f32(q: &[f32], x: &[f32], d: usize, ranges: &[(usize, usize)]) -> Result<Vec<f32>> {
    let n = rows_of(x, d, "x")?;
    check_query(q, d)?;
    score_ranges(n, ranges, |r| dot(q, &x[r * d..(r + 1) * d]))
}

/// `kind` = "bfloat16" or "float16"; codes are the raw 16-bit patterns.
pub fn score_half(
    q: &[f32],
    codes: &[u16],
    d: usize,
    kind: &str,
    ranges: &[(usize, usize)],
) -> Result<Vec<f32>> {
    let n = rows_of(codes, d, "codes")?;
    check_query(q, d)?;
    match kind {
        "bfloat16" => score_ranges(n, ranges, |r| {
            codes[r * d..(r + 1) * d]
                .iter()
                .zip(q)
                .map(|(&c, &v)| bf16::from_bits(c).to_f32() * v)
                .sum()
        }),
        "float16" => score_ranges(n, ranges, |r| {
            codes[r * d..(r + 1) * d]
                .iter()
                .zip(q)
                .map(|(&c, &v)| f16::from_bits(c).to_f32() * v)
                .sum()
        }),
        other => Err(FvxError::Value(format!("unknown half codec '{other}'"))),
    }
}

/// Inner product with the int8-decoded vector without decoding it:
/// q . (mid + scale * c) = q . mid + sum_j (q_j * scale_j) * c_j
pub fn score_int8(
    q: &[f32],
    codes: &[i8],
    d: usize,
    mid: &[f32],
    scale: &[f32],
    ranges: &[(usize, usize)],
) -> Result<Vec<f32>> {
    let n = rows_of(codes, d, "codes")?;
    check_query(q, d)?;
    if mid.len() != d || scale.len() != d {
        return Err(FvxError::Shape(format!(
            "int8 parameters must have length {d}"
        )));
    }
    let qm = dot(q, mid);
    let qs: Vec<f32> = q.iter().zip(scale).map(|(a, b)| a * b).collect();
    score_ranges(n, ranges, |r| {
        let row = &codes[r * d..(r + 1) * d];
        let mut acc = [0f32; 8];
        let main = d / 8 * 8;
        for (cq, cc) in qs[..main].chunks_exact(8).zip(row[..main].chunks_exact(8)) {
            for ((a, &w), &c) in acc.iter_mut().zip(cq).zip(cc) {
                *a += w * c as f32;
            }
        }
        let mut s: f32 = acc.iter().sum();
        for (&w, &c) in qs[main..].iter().zip(&row[main..]) {
            s += w * c as f32;
        }
        qm + s
    })
}

#[inline]
pub fn hamming(a: &[u8], b: &[u8]) -> u32 {
    let main = a.len() / 8 * 8;
    let mut h = 0u32;
    for (ca, cb) in a[..main].chunks_exact(8).zip(b[..main].chunks_exact(8)) {
        let x = u64::from_ne_bytes(ca.try_into().expect("8 bytes"))
            ^ u64::from_ne_bytes(cb.try_into().expect("8 bytes"));
        h += x.count_ones();
    }
    for (x, y) in a[main..].iter().zip(&b[main..]) {
        h += (x ^ y).count_ones();
    }
    h
}

/// `qbits` is the query encoded with the same binary codec (width ceil(d/8) bytes).
pub fn score_binary(
    qbits: &[u8],
    codes: &[u8],
    d: usize,
    ranges: &[(usize, usize)],
) -> Result<Vec<f32>> {
    let w = binary_width(d);
    let n = rows_of(codes, w, "codes")?;
    if qbits.len() != w {
        return Err(FvxError::Shape(format!(
            "query code has {} bytes, expected {w}",
            qbits.len()
        )));
    }
    score_ranges(n, ranges, |r| {
        d as f32 - 2.0 * hamming(qbits, &codes[r * w..(r + 1) * w]) as f32
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{decode_bf16, decode_int8, encode_bf16, encode_binary, encode_int8};
    use crate::testutil::Rng;

    #[test]
    fn ranges_concatenate_in_order() {
        let d = 3;
        let x: Vec<f32> = (0..15).map(|v| v as f32).collect();
        let s = score_f32(&[1.0, 0.0, 0.0], &x, d, &[(3, 5), (0, 1)]).unwrap();
        assert_eq!(s, vec![9.0, 12.0, 0.0]);
    }

    #[test]
    fn half_and_int8_match_decoded_dot() {
        let mut r = Rng::new(9);
        let (n, d) = (300, 37);
        let x = r.matrix(n, d);
        let q = r.matrix(1, d);
        let all = [(0usize, n)];
        let bf = encode_bf16(&x);
        let s = score_half(&q, &bf, d, "bfloat16", &all).unwrap();
        let dec = decode_bf16(&bf);
        for (i, v) in s.iter().enumerate() {
            assert!((v - dot(&q, &dec[i * d..(i + 1) * d])).abs() < 1e-4);
        }
        let mid = vec![0.0; d];
        let scale = vec![1.0 / 127.0; d];
        let c = encode_int8(&x, d, &mid, &scale).unwrap();
        let s = score_int8(&q, &c, d, &mid, &scale, &all).unwrap();
        let dec = decode_int8(&c, d, &mid, &scale).unwrap();
        for (i, v) in s.iter().enumerate() {
            assert!((v - dot(&q, &dec[i * d..(i + 1) * d])).abs() < 1e-4);
        }
    }

    #[test]
    fn binary_score_counts_agreement() {
        let d = 70;
        let mut r = Rng::new(4);
        let x = r.matrix(20, d);
        let mean = vec![0.0; d];
        let codes = encode_binary(&x, d, &mean).unwrap();
        let w = binary_width(d);
        let s = score_binary(&codes[..w], &codes, d, &[(0, 20)]).unwrap();
        assert_eq!(s[0], d as f32); // identical code: full agreement
        assert!(s.iter().all(|&v| v <= d as f32 && v >= -(d as f32)));
    }
}
