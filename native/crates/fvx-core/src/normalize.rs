//! L2 normalisation (cosine similarity == inner product of unit vectors) and
//! Matryoshka-style truncation (keep the first `dim` components, then re-normalise).

use crate::{rows_of, Result};
use rayon::prelude::*;

/// Scale every row to unit length in place. Rows with norm below `eps` are divided
/// by `eps` (a zero row stays zero), matching `fabric_search._indexing.vectors.l2_normalize`.
pub fn l2_normalize_inplace(x: &mut [f32], d: usize, eps: f32) -> Result<()> {
    rows_of(x, d, "x")?;
    x.par_chunks_mut(d).with_min_len(64).for_each(|row| {
        let ss: f32 = row.iter().map(|v| v * v).sum();
        let n = ss.sqrt().max(eps);
        for v in row.iter_mut() {
            *v /= n;
        }
    });
    Ok(())
}

/// Keep the first `dim` columns of each row; optionally re-normalise.
/// Only meaningful for embedding models trained for truncation (Matryoshka / MRL),
/// e.g. OpenAI text-embedding-3-*. For other models it destroys accuracy.
pub fn truncate(x: &[f32], d: usize, dim: usize, renormalize: bool, eps: f32) -> Result<Vec<f32>> {
    let n = rows_of(x, d, "x")?;
    if dim == 0 || dim > d {
        return Err(crate::FvxError::Value(format!(
            "truncate dimension {dim} must be in 1..={d}"
        )));
    }
    let mut out = vec![0f32; n * dim];
    out.par_chunks_mut(dim)
        .zip(x.par_chunks(d))
        .with_min_len(64)
        .for_each(|(o, r)| o.copy_from_slice(&r[..dim]));
    if renormalize {
        l2_normalize_inplace(&mut out, dim, eps)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::Rng;

    #[test]
    fn rows_become_unit_length_and_zero_stays_zero() {
        let mut x = Rng::new(3).matrix(100, 33);
        x[33..66].iter_mut().for_each(|v| *v = 0.0);
        l2_normalize_inplace(&mut x, 33, 1e-12).unwrap();
        for (i, row) in x.chunks(33).enumerate() {
            let n: f32 = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            if i == 1 {
                assert_eq!(n, 0.0);
            } else {
                assert!((n - 1.0).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn truncate_keeps_prefix() {
        let x: Vec<f32> = (0..12).map(|v| v as f32 + 1.0).collect();
        let t = truncate(&x, 4, 2, false, 1e-12).unwrap();
        assert_eq!(t, vec![1.0, 2.0, 5.0, 6.0, 9.0, 10.0]);
        assert!(truncate(&x, 4, 5, false, 1e-12).is_err());
    }
}
