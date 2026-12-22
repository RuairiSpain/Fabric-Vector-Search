//! Compressed vector codecs (the Lakehouse equivalent of Azure AI Search narrow types
//! and scalar / binary quantization).
//!
//! | codec    | bytes / dim | encode                                     |
//! |----------|-------------|--------------------------------------------|
//! | float32  | 4           | as is                                      |
//! | bfloat16 | 2           | round-to-nearest-even of the top 16 bits   |
//! | float16  | 2           | IEEE half, round-to-nearest-even           |
//! | int8     | 1           | per-dimension affine: round((x-mid)/scale) |
//! | binary   | 1/8         | bit j = x_j > mean_j, packed MSB first     |
//!
//! int8 and binary need calibration parameters (computed in Python from a sample,
//! stored with each index version). Centroids are never compressed.

use crate::{rows_of, FvxError, Result};
use half::{bf16, f16};
use rayon::prelude::*;

pub fn encode_bf16(x: &[f32]) -> Vec<u16> {
    x.par_iter()
        .with_min_len(4096)
        .map(|&v| bf16::from_f32(v).to_bits())
        .collect()
}

pub fn decode_bf16(c: &[u16]) -> Vec<f32> {
    c.par_iter()
        .with_min_len(4096)
        .map(|&b| bf16::from_bits(b).to_f32())
        .collect()
}

pub fn encode_f16(x: &[f32]) -> Vec<u16> {
    x.par_iter()
        .with_min_len(4096)
        .map(|&v| f16::from_f32(v).to_bits())
        .collect()
}

pub fn decode_f16(c: &[u16]) -> Vec<f32> {
    c.par_iter()
        .with_min_len(4096)
        .map(|&b| f16::from_bits(b).to_f32())
        .collect()
}

fn check_params(d: usize, a: &[f32], b: &[f32], what: &str) -> Result<()> {
    if a.len() != d || b.len() != d {
        return Err(FvxError::Shape(format!(
            "{what} parameters must have length {d}"
        )));
    }
    Ok(())
}

/// code = clamp(round_ties_even((x - mid) / scale), -127, 127); scale <= 0 encodes 0.
pub fn encode_int8(x: &[f32], d: usize, mid: &[f32], scale: &[f32]) -> Result<Vec<i8>> {
    rows_of(x, d, "x")?;
    check_params(d, mid, scale, "int8")?;
    let mut out = vec![0i8; x.len()];
    out.par_chunks_mut(d)
        .zip(x.par_chunks(d))
        .with_min_len(64)
        .for_each(|(o, r)| {
            for (((o, &v), &m), &s) in o.iter_mut().zip(r).zip(mid).zip(scale) {
                let q = if s > 0.0 {
                    ((v - m) / s).round_ties_even()
                } else {
                    0.0
                };
                *o = q.clamp(-127.0, 127.0) as i8;
            }
        });
    Ok(out)
}

pub fn decode_int8(c: &[i8], d: usize, mid: &[f32], scale: &[f32]) -> Result<Vec<f32>> {
    rows_of(c, d, "codes")?;
    check_params(d, mid, scale, "int8")?;
    let mut out = vec![0f32; c.len()];
    out.par_chunks_mut(d)
        .zip(c.par_chunks(d))
        .with_min_len(64)
        .for_each(|(o, r)| {
            for (((o, &q), &m), &s) in o.iter_mut().zip(r).zip(mid).zip(scale) {
                *o = m + s * q as f32;
            }
        });
    Ok(out)
}

/// Bytes per binary code of dimension `d`.
pub fn binary_width(d: usize) -> usize {
    d.div_ceil(8)
}

/// bit j = x_j > mean_j, packed most-significant-bit first (same as numpy.packbits).
pub fn encode_binary(x: &[f32], d: usize, mean: &[f32]) -> Result<Vec<u8>> {
    let n = rows_of(x, d, "x")?;
    if mean.len() != d {
        return Err(FvxError::Shape(format!("binary mean must have length {d}")));
    }
    let w = binary_width(d);
    let mut out = vec![0u8; n * w];
    if n == 0 {
        return Ok(out);
    }
    out.par_chunks_mut(w)
        .zip(x.par_chunks(d))
        .with_min_len(64)
        .for_each(|(o, r)| {
            for (j, (&v, &m)) in r.iter().zip(mean).enumerate() {
                if v > m {
                    o[j / 8] |= 0x80u8 >> (j % 8);
                }
            }
        });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::Rng;

    #[test]
    fn half_roundtrip_error_is_small() {
        let x = Rng::new(2).matrix(1, 4096);
        type Enc = fn(&[f32]) -> Vec<u16>;
        type Dec = fn(&[u16]) -> Vec<f32>;
        let cases: [(Enc, Dec, f32); 2] = [
            (encode_bf16, decode_bf16, 8e-3),
            (encode_f16, decode_f16, 1e-3),
        ];
        for (enc, dec, tol) in cases {
            let y = dec(&enc(&x));
            for (a, b) in x.iter().zip(&y) {
                assert!(
                    (a - b).abs() <= tol * a.abs().max(1e-3) + 1e-6,
                    "{a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn bf16_rounds_to_nearest_even() {
        // 1 + 2^-8 is exactly half-way between two bf16 values: ties go to the even one (1.0)
        let v = 1.0f32 + 2f32.powi(-8);
        assert_eq!(bf16::from_bits(encode_bf16(&[v])[0]).to_f32(), 1.0);
    }

    #[test]
    fn int8_roundtrip_and_clipping() {
        let d = 4;
        let mid = vec![0.0; d];
        let scale = vec![0.01, 0.01, 0.0, 0.01];
        let x = vec![0.5, -0.5, 0.3, 9.0];
        let c = encode_int8(&x, d, &mid, &scale).unwrap();
        assert_eq!(c, vec![50, -50, 0, 127]);
        let y = decode_int8(&c, d, &mid, &scale).unwrap();
        assert!((y[0] - 0.5).abs() < 1e-6 && y[2] == 0.0 && (y[3] - 1.27).abs() < 1e-6);
    }

    #[test]
    fn binary_packs_msb_first() {
        let d = 10;
        let mut x = vec![-1.0f32; d];
        x[0] = 1.0;
        x[9] = 1.0;
        let c = encode_binary(&x, d, &[0.0; 10]).unwrap();
        assert_eq!(c, vec![0b1000_0000, 0b0100_0000]);
    }
}
