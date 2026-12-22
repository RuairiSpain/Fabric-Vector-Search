//! Fused nearest-centroid assignment.
//!
//! NumPy computes `X @ C.T` for a whole chunk (65 536 rows x nlist floats, up to 1 GB
//! for nlist = 4096), writes it to memory, then reads it again for `argmin`.
//! Here each thread multiplies a small tile of rows (sized to stay in L2 cache) with
//! all centroids and reduces it to the best `topn` lists immediately, so the
//! n x nlist matrix never exists. Matrix tiles use `matrixmultiply::sgemm`, which picks
//! AVX/FMA kernels at runtime.

use crate::{rows_of, FvxError, Metric, Result};
use matrixmultiply::sgemm;
use rayon::prelude::*;

/// Result of [`assign`]: `n x topn` scores and labels, row-major.
/// Cosine scores are inner products (higher is closer); Euclidean scores are squared
/// distances (lower is closer). When `topn > nlist` the extra slots hold NaN / -1.
#[derive(Debug, Clone)]
pub struct Assignment {
    pub scores: Vec<f32>,
    pub labels: Vec<i64>,
    pub topn: usize,
}

/// Rows per tile so that one tile of scores is about 1M floats (4 MB).
fn tile_rows(k: usize) -> usize {
    ((1usize << 20) / k.max(1)).clamp(16, 256)
}

#[inline]
fn better(metric: Metric, a: f32, b: f32) -> bool {
    match metric {
        Metric::Cosine => a > b,
        Metric::Euclidean => a < b,
    }
}

/// Assign each row of `x` (`n x d`) to its `topn` nearest centroids (`k x d`).
pub fn assign(
    x: &[f32],
    centroids: &[f32],
    d: usize,
    metric: Metric,
    topn: usize,
) -> Result<Assignment> {
    let n = rows_of(x, d, "x")?;
    let k = rows_of(centroids, d, "centroids")?;
    if k == 0 {
        return Err(FvxError::Value("need at least one centroid".into()));
    }
    if topn == 0 {
        return Err(FvxError::Value("topn must be >= 1".into()));
    }
    let keep = topn.min(k);
    let c_sq: Vec<f32> = centroids
        .chunks_exact(d)
        .map(|c| c.iter().map(|v| v * v).sum())
        .collect();
    let mut scores = vec![f32::NAN; n * topn];
    let mut labels = vec![-1i64; n * topn];
    let tr = tile_rows(k);

    scores
        .par_chunks_mut(tr * topn)
        .zip(labels.par_chunks_mut(tr * topn))
        .enumerate()
        .for_each(|(b, (s_blk, l_blk))| {
            let r0 = b * tr;
            let m = s_blk.len() / topn;
            let xb = &x[r0 * d..(r0 + m) * d];
            let mut tile = vec![0f32; m * k];
            // tile (m x k) = xb (m x d, row stride d) * C^T (d x k: element (p, j) = C[j*d + p])
            // SAFETY: the pointers cover m*d, k*d and m*k floats with the strides given.
            unsafe {
                sgemm(
                    m,
                    d,
                    k,
                    1.0,
                    xb.as_ptr(),
                    d as isize,
                    1,
                    centroids.as_ptr(),
                    1,
                    d as isize,
                    0.0,
                    tile.as_mut_ptr(),
                    k as isize,
                    1,
                );
            }
            let mut best: Vec<(f32, usize)> = Vec::with_capacity(keep + 1);
            for (i, row) in tile.chunks_exact_mut(k).enumerate() {
                if metric == Metric::Euclidean {
                    let xs: f32 = xb[i * d..(i + 1) * d].iter().map(|v| v * v).sum();
                    for (v, cs) in row.iter_mut().zip(&c_sq) {
                        *v = (xs + cs - 2.0 * *v).max(0.0);
                    }
                }
                let s_row = &mut s_blk[i * topn..(i + 1) * topn];
                let l_row = &mut l_blk[i * topn..(i + 1) * topn];
                if keep == 1 {
                    let mut bi = 0usize;
                    for (j, &v) in row.iter().enumerate().skip(1) {
                        if better(metric, v, row[bi]) {
                            bi = j;
                        }
                    }
                    s_row[0] = row[bi];
                    l_row[0] = bi as i64;
                } else {
                    // small sorted list; ties keep the lower centroid id (like numpy argsort)
                    best.clear();
                    for (j, &v) in row.iter().enumerate() {
                        if best.len() < keep || better(metric, v, best[best.len() - 1].0) {
                            let pos = best
                                .iter()
                                .position(|&(bv, _)| better(metric, v, bv))
                                .unwrap_or(best.len());
                            best.insert(pos, (v, j));
                            if best.len() > keep {
                                best.pop();
                            }
                        }
                    }
                    for (t, &(v, j)) in best.iter().enumerate() {
                        s_row[t] = v;
                        l_row[t] = j as i64;
                    }
                }
            }
        });
    Ok(Assignment {
        scores,
        labels,
        topn,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::Rng;
    use crate::{dot, normalize::l2_normalize_inplace};

    fn naive(x: &[f32], c: &[f32], d: usize, metric: Metric) -> Vec<i64> {
        x.chunks(d)
            .map(|r| {
                let mut bi = 0usize;
                let mut bv = f32::NAN;
                for (j, cj) in c.chunks(d).enumerate() {
                    let v = match metric {
                        Metric::Cosine => dot(r, cj),
                        Metric::Euclidean => r.iter().zip(cj).map(|(a, b)| (a - b) * (a - b)).sum(),
                    };
                    if j == 0 || better(metric, v, bv) {
                        bi = j;
                        bv = v;
                    }
                }
                bi as i64
            })
            .collect()
    }

    #[test]
    fn matches_naive_cosine_and_euclidean() {
        let mut r = Rng::new(7);
        let (n, d, k) = (1000, 24, 37);
        let mut x = r.matrix(n, d);
        let mut c = r.matrix(k, d);
        l2_normalize_inplace(&mut x, d, 1e-12).unwrap();
        l2_normalize_inplace(&mut c, d, 1e-12).unwrap();
        for metric in [Metric::Cosine, Metric::Euclidean] {
            let a = assign(&x, &c, d, metric, 1).unwrap();
            let want = naive(&x, &c, d, metric);
            let agree = a.labels.iter().zip(&want).filter(|(p, q)| p == q).count();
            assert!(agree as f64 >= 0.999 * n as f64, "{metric:?}: {agree}/{n}");
        }
    }

    #[test]
    fn topn_is_sorted_and_padded() {
        let mut r = Rng::new(11);
        let (n, d, k) = (50, 8, 5);
        let x = r.matrix(n, d);
        let c = r.matrix(k, d);
        let a = assign(&x, &c, d, Metric::Cosine, 7).unwrap();
        for i in 0..n {
            let s = &a.scores[i * 7..i * 7 + 7];
            assert!(s[0] >= s[1] && s[1] >= s[2] && s[3] >= s[4]);
            assert!(s[5].is_nan() && a.labels[i * 7 + 6] == -1);
        }
        let one = assign(&x, &c, d, Metric::Cosine, 1).unwrap();
        for (i, l) in one.labels.iter().enumerate() {
            assert_eq!(*l, a.labels[i * 7]);
        }
    }

    #[test]
    fn rejects_bad_shapes() {
        assert!(assign(&[1.0; 10], &[1.0; 4], 4, Metric::Cosine, 1).is_err());
        assert!(assign(&[1.0; 8], &[], 4, Metric::Cosine, 1).is_err());
    }
}
