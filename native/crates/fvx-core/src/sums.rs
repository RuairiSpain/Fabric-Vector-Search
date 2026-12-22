//! Per-cluster sums for the e-means / k-means update step.
//!
//! A counting sort groups row indices by label in O(n); each cluster's rows are then
//! summed by one task into its own output row, so threads never contend and no
//! per-thread k x d accumulator is needed (that would be 50 MB per thread at
//! nlist 4096, d 1536). Sums are f64 so large clusters do not lose precision.

use crate::{rows_of, FvxError, Result};
use rayon::prelude::*;

/// Returns `(sums k x d as f64, counts k)`.
pub fn cluster_sums(labels: &[i64], x: &[f32], d: usize, k: usize) -> Result<(Vec<f64>, Vec<i64>)> {
    let n = rows_of(x, d, "x")?;
    if labels.len() != n {
        return Err(FvxError::Shape(format!(
            "labels has {} rows, x has {n}",
            labels.len()
        )));
    }
    let mut counts = vec![0i64; k];
    for &l in labels {
        if l < 0 || l as usize >= k {
            return Err(FvxError::Value(format!("label {l} outside 0..{k}")));
        }
        counts[l as usize] += 1;
    }
    let mut offsets = vec![0usize; k + 1];
    for (c, &cnt) in counts.iter().enumerate() {
        offsets[c + 1] = offsets[c] + cnt as usize;
    }
    let mut fill = offsets.clone();
    let mut perm = vec![0usize; n];
    for (r, &l) in labels.iter().enumerate() {
        let slot = &mut fill[l as usize];
        perm[*slot] = r; // stable: rows keep their original order inside a cluster
        *slot += 1;
    }
    let mut sums = vec![0f64; k * d];
    sums.par_chunks_mut(d).enumerate().for_each(|(c, out)| {
        for &r in &perm[offsets[c]..offsets[c + 1]] {
            for (o, v) in out.iter_mut().zip(&x[r * d..(r + 1) * d]) {
                *o += *v as f64;
            }
        }
    });
    Ok((sums, counts))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::Rng;

    #[test]
    fn matches_naive() {
        let mut r = Rng::new(5);
        let (n, d, k) = (2000, 9, 13);
        let x = r.matrix(n, d);
        let labels: Vec<i64> = (0..n).map(|_| (r.next_u64() % k as u64) as i64).collect();
        let (s, c) = cluster_sums(&labels, &x, d, k).unwrap();
        let mut want = vec![0f64; k * d];
        let mut wc = vec![0i64; k];
        for (i, &l) in labels.iter().enumerate() {
            wc[l as usize] += 1;
            for j in 0..d {
                want[l as usize * d + j] += x[i * d + j] as f64;
            }
        }
        assert_eq!(c, wc);
        for (a, b) in s.iter().zip(&want) {
            assert!((a - b).abs() < 1e-9);
        }
    }

    #[test]
    fn empty_clusters_and_bad_labels() {
        let (s, c) = cluster_sums(&[0, 0], &[1.0, 2.0, 3.0, 4.0], 2, 3).unwrap();
        assert_eq!(c, vec![2, 0, 0]);
        assert_eq!(&s[..2], &[4.0, 6.0]);
        assert!(cluster_sums(&[3], &[1.0, 2.0], 2, 3).is_err());
    }
}
