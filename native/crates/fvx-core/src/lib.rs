//! # fvx-core
//!
//! Pure-Rust compute kernels for the Fabric e-means IVF vector index.
//! Every function here has a NumPy twin in `src/fabric_search/_native/_reference.py` with the
//! same inputs, outputs and rounding rules; the parity tests compare the two.
//!
//! Layout conventions (all row-major, C order):
//! * a matrix of `n` vectors of dimension `d` is a flat `&[f32]` of length `n * d`
//! * centroids are always `f32` (they are tiny; precision there is free)
//! * ranges are half-open `(start, end)` row intervals, used to scan IVF lists that
//!   are stored contiguously (rows sorted by `cluster_id`)
//!
//! Parallelism: rayon's global pool. Set `RAYON_NUM_THREADS` or call
//! `fabric_search._native.configure_threads(n)` from Python before the first kernel call.

pub mod assign;
pub mod codec;
pub mod normalize;
pub mod score;
pub mod sums;

use std::fmt;

/// Similarity metric. `Cosine` expects unit-length rows and returns inner products
/// (higher is closer). `Euclidean` returns squared L2 distances (lower is closer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    Cosine,
    Euclidean,
}

impl Metric {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "cosine" | "ip" | "inner_product" => Ok(Metric::Cosine),
            "euclidean" | "l2" => Ok(Metric::Euclidean),
            other => Err(FvxError::Value(format!(
                "unknown metric '{other}' (use cosine or euclidean)"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum FvxError {
    Shape(String),
    Value(String),
}

impl fmt::Display for FvxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FvxError::Shape(m) => write!(f, "shape error: {m}"),
            FvxError::Value(m) => write!(f, "value error: {m}"),
        }
    }
}

impl std::error::Error for FvxError {}

pub type Result<T> = std::result::Result<T, FvxError>;

/// Check that a flat buffer holds whole rows of width `d`; returns the row count.
pub(crate) fn rows_of<T>(buf: &[T], d: usize, name: &str) -> Result<usize> {
    if d == 0 {
        return Err(FvxError::Shape(format!("{name}: dimension must be > 0")));
    }
    if buf.len() % d != 0 {
        return Err(FvxError::Shape(format!(
            "{name}: length {} is not a multiple of the row width {d}",
            buf.len()
        )));
    }
    Ok(buf.len() / d)
}

/// Validate half-open row ranges against `n` rows; returns the total row count.
pub(crate) fn check_ranges(ranges: &[(usize, usize)], n: usize) -> Result<usize> {
    let mut total = 0usize;
    for &(s, e) in ranges {
        if s > e || e > n {
            return Err(FvxError::Value(format!(
                "range ({s}, {e}) is outside 0..{n}"
            )));
        }
        total += e - s;
    }
    Ok(total)
}

/// Inner product with 8 independent accumulators so LLVM can vectorise it
/// (SSE2 on the x86-64 baseline, AVX2/AVX-512 when built with a higher target-cpu).
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0f32; 8];
    let main = a.len() / 8 * 8;
    let (a_main, a_tail) = a.split_at(main);
    let (b_main, b_tail) = b.split_at(main);
    for (ca, cb) in a_main.chunks_exact(8).zip(b_main.chunks_exact(8)) {
        for ((acc_l, x), y) in acc.iter_mut().zip(ca).zip(cb) {
            *acc_l += x * y;
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in a_tail.iter().zip(b_tail) {
        s += x * y;
    }
    s
}

#[cfg(test)]
pub(crate) mod testutil {
    /// Small deterministic generator (xorshift64*), so tests need no extra crates.
    pub struct Rng(u64);
    impl Rng {
        pub fn new(seed: u64) -> Self {
            Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
        }
        pub fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        /// Uniform in [-1, 1).
        pub fn uniform(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
        pub fn matrix(&mut self, n: usize, d: usize) -> Vec<f32> {
            (0..n * d).map(|_| self.uniform()).collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_matches_naive() {
        let mut r = testutil::Rng::new(1);
        for len in [1usize, 7, 8, 9, 31, 384, 1536] {
            let a = r.matrix(1, len);
            let b = r.matrix(1, len);
            let naive: f64 = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (*x as f64) * (*y as f64))
                .sum();
            assert!((dot(&a, &b) as f64 - naive).abs() < 1e-3, "len {len}");
        }
    }

    #[test]
    fn metric_parse() {
        assert_eq!(Metric::parse("COSINE").unwrap(), Metric::Cosine);
        assert_eq!(Metric::parse("l2").unwrap(), Metric::Euclidean);
        assert!(Metric::parse("manhattan").is_err());
    }

    #[test]
    fn ranges_are_checked() {
        assert_eq!(check_ranges(&[(0, 2), (5, 9)], 10).unwrap(), 6);
        assert!(check_ranges(&[(3, 2)], 10).is_err());
        assert!(check_ranges(&[(0, 11)], 10).is_err());
    }
}
