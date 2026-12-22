//! `fabric_search_native`: thin PyO3 bindings over fvx-core.
//!
//! Rules every binding follows:
//! * inputs are NumPy arrays; C-contiguous arrays are read in place (no copy), the
//!   Python wrapper (`fabric_search._native.kernels`) makes anything else contiguous first
//! * the GIL is released while a kernel runs, so other notebook threads keep working
//! * shape / value problems raise `ValueError` with the fvx-core message

use fvx_core::{assign, codec, normalize, score, sums, FvxError, Metric};
use numpy::ndarray::{Array1, Array2, Dimension};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn err(e: FvxError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn contiguous<'a, T: numpy::Element, D: Dimension>(
    a: &'a numpy::PyReadonlyArray<'_, T, D>,
    name: &str,
) -> PyResult<&'a [T]> {
    a.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a C-contiguous array")))
}

fn ranges_of(
    starts: Option<PyReadonlyArray1<'_, i64>>,
    ends: Option<PyReadonlyArray1<'_, i64>>,
    n: usize,
) -> PyResult<Vec<(usize, usize)>> {
    match (starts, ends) {
        (None, None) => Ok(vec![(0, n)]),
        (Some(s), Some(e)) => {
            let s = contiguous(&s, "starts")?;
            let e = contiguous(&e, "ends")?;
            if s.len() != e.len() {
                return Err(PyValueError::new_err(
                    "starts and ends must have the same length",
                ));
            }
            s.iter()
                .zip(e)
                .map(|(&a, &b)| {
                    if a < 0 || b < 0 {
                        Err(PyValueError::new_err("ranges must be non-negative"))
                    } else {
                        Ok((a as usize, b as usize))
                    }
                })
                .collect()
        }
        _ => Err(PyValueError::new_err(
            "pass both starts and ends, or neither",
        )),
    }
}

fn to_2d<T: numpy::Element>(
    py: Python<'_>,
    v: Vec<T>,
    n: usize,
    d: usize,
) -> PyResult<Bound<'_, PyArray2<T>>> {
    let a = Array2::from_shape_vec((n, d), v).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(a.into_pyarray(py))
}

fn to_1d<T: numpy::Element>(py: Python<'_>, v: Vec<T>) -> Bound<'_, PyArray1<T>> {
    Array1::from_vec(v).into_pyarray(py)
}

/// Unit-normalise each row (returns a new array).
#[pyfunction]
#[pyo3(signature = (x, eps = 1e-12))]
fn l2_normalize<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    eps: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (n, d) = (x.shape()[0], x.shape()[1]);
    let mut v = contiguous(&x, "x")?.to_vec();
    if n > 0 {
        py.detach(|| normalize::l2_normalize_inplace(&mut v, d, eps))
            .map_err(err)?;
    }
    to_2d(py, v, n, d)
}

/// Keep the first `dim` columns, optionally re-normalise (Matryoshka truncation).
#[pyfunction]
#[pyo3(signature = (x, dim, renormalize = true, eps = 1e-12))]
fn truncate<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    dim: usize,
    renormalize: bool,
    eps: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (n, d) = (x.shape()[0], x.shape()[1]);
    let s = contiguous(&x, "x")?;
    let v = py
        .detach(|| normalize::truncate(s, d, dim, renormalize, eps))
        .map_err(err)?;
    to_2d(py, v, n, dim)
}

/// Nearest-centroid assignment. Returns (scores n x topn float32, labels n x topn int64).
#[pyfunction]
#[pyo3(signature = (x, centroids, metric = "cosine", topn = 1))]
#[allow(clippy::type_complexity)]
fn assign_lists<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    centroids: PyReadonlyArray2<'py, f32>,
    metric: &str,
    topn: usize,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<i64>>)> {
    let n = x.shape()[0];
    let d = x.shape()[1];
    if centroids.shape()[1] != d {
        return Err(PyValueError::new_err(
            "x and centroids have different dimensions",
        ));
    }
    let m = Metric::parse(metric).map_err(err)?;
    let xs = contiguous(&x, "x")?;
    let cs = contiguous(&centroids, "centroids")?;
    let a = py
        .detach(|| assign::assign(xs, cs, d, m, topn))
        .map_err(err)?;
    Ok((to_2d(py, a.scores, n, topn)?, to_2d(py, a.labels, n, topn)?))
}

/// Per-cluster sums (float64, k x d) and counts (int64, k).
#[pyfunction]
#[allow(clippy::type_complexity)]
fn cluster_sums<'py>(
    py: Python<'py>,
    labels: PyReadonlyArray1<'py, i64>,
    x: PyReadonlyArray2<'py, f32>,
    k: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<i64>>)> {
    let d = x.shape()[1];
    let l = contiguous(&labels, "labels")?;
    let xs = contiguous(&x, "x")?;
    let (s, c) = py.detach(|| sums::cluster_sums(l, xs, d, k)).map_err(err)?;
    Ok((to_2d(py, s, k, d)?, to_1d(py, c)))
}

#[pyfunction]
fn encode_bf16<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<u16>>> {
    let (n, d) = (x.shape()[0], x.shape()[1]);
    let s = contiguous(&x, "x")?;
    let v = py.detach(|| codec::encode_bf16(s));
    to_2d(py, v, n, d)
}

#[pyfunction]
fn decode_bf16<'py>(
    py: Python<'py>,
    c: PyReadonlyArray2<'py, u16>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (n, d) = (c.shape()[0], c.shape()[1]);
    let s = contiguous(&c, "codes")?;
    let v = py.detach(|| codec::decode_bf16(s));
    to_2d(py, v, n, d)
}

#[pyfunction]
fn encode_f16<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<u16>>> {
    let (n, d) = (x.shape()[0], x.shape()[1]);
    let s = contiguous(&x, "x")?;
    let v = py.detach(|| codec::encode_f16(s));
    to_2d(py, v, n, d)
}

#[pyfunction]
fn decode_f16<'py>(
    py: Python<'py>,
    c: PyReadonlyArray2<'py, u16>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (n, d) = (c.shape()[0], c.shape()[1]);
    let s = contiguous(&c, "codes")?;
    let v = py.detach(|| codec::decode_f16(s));
    to_2d(py, v, n, d)
}

#[pyfunction]
fn encode_int8<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    mid: PyReadonlyArray1<'py, f32>,
    scale: PyReadonlyArray1<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<i8>>> {
    let (n, d) = (x.shape()[0], x.shape()[1]);
    let (s, m, sc) = (
        contiguous(&x, "x")?,
        contiguous(&mid, "mid")?,
        contiguous(&scale, "scale")?,
    );
    let v = py.detach(|| codec::encode_int8(s, d, m, sc)).map_err(err)?;
    to_2d(py, v, n, d)
}

#[pyfunction]
fn decode_int8<'py>(
    py: Python<'py>,
    c: PyReadonlyArray2<'py, i8>,
    mid: PyReadonlyArray1<'py, f32>,
    scale: PyReadonlyArray1<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (n, d) = (c.shape()[0], c.shape()[1]);
    let (s, m, sc) = (
        contiguous(&c, "codes")?,
        contiguous(&mid, "mid")?,
        contiguous(&scale, "scale")?,
    );
    let v = py.detach(|| codec::decode_int8(s, d, m, sc)).map_err(err)?;
    to_2d(py, v, n, d)
}

#[pyfunction]
fn encode_binary<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    mean: PyReadonlyArray1<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    let (n, d) = (x.shape()[0], x.shape()[1]);
    let (s, m) = (contiguous(&x, "x")?, contiguous(&mean, "mean")?);
    let v = py.detach(|| codec::encode_binary(s, d, m)).map_err(err)?;
    to_2d(py, v, n, codec::binary_width(d))
}

#[pyfunction]
#[pyo3(signature = (q, x, starts = None, ends = None))]
fn score_f32<'py>(
    py: Python<'py>,
    q: PyReadonlyArray1<'py, f32>,
    x: PyReadonlyArray2<'py, f32>,
    starts: Option<PyReadonlyArray1<'py, i64>>,
    ends: Option<PyReadonlyArray1<'py, i64>>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let (n, d) = (x.shape()[0], x.shape()[1]);
    let r = ranges_of(starts, ends, n)?;
    let (qs, xs) = (contiguous(&q, "q")?, contiguous(&x, "x")?);
    let v = py.detach(|| score::score_f32(qs, xs, d, &r)).map_err(err)?;
    Ok(to_1d(py, v))
}

#[pyfunction]
#[pyo3(signature = (q, codes, kind, starts = None, ends = None))]
fn score_half<'py>(
    py: Python<'py>,
    q: PyReadonlyArray1<'py, f32>,
    codes: PyReadonlyArray2<'py, u16>,
    kind: &str,
    starts: Option<PyReadonlyArray1<'py, i64>>,
    ends: Option<PyReadonlyArray1<'py, i64>>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let (n, d) = (codes.shape()[0], codes.shape()[1]);
    let r = ranges_of(starts, ends, n)?;
    let (qs, cs) = (contiguous(&q, "q")?, contiguous(&codes, "codes")?);
    let kind = kind.to_string();
    let v = py
        .detach(|| score::score_half(qs, cs, d, &kind, &r))
        .map_err(err)?;
    Ok(to_1d(py, v))
}

#[pyfunction]
#[pyo3(signature = (q, codes, mid, scale, starts = None, ends = None))]
#[allow(clippy::too_many_arguments)]
fn score_int8<'py>(
    py: Python<'py>,
    q: PyReadonlyArray1<'py, f32>,
    codes: PyReadonlyArray2<'py, i8>,
    mid: PyReadonlyArray1<'py, f32>,
    scale: PyReadonlyArray1<'py, f32>,
    starts: Option<PyReadonlyArray1<'py, i64>>,
    ends: Option<PyReadonlyArray1<'py, i64>>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let (n, d) = (codes.shape()[0], codes.shape()[1]);
    let r = ranges_of(starts, ends, n)?;
    let (qs, cs) = (contiguous(&q, "q")?, contiguous(&codes, "codes")?);
    let (m, sc) = (contiguous(&mid, "mid")?, contiguous(&scale, "scale")?);
    let v = py
        .detach(|| score::score_int8(qs, cs, d, m, sc, &r))
        .map_err(err)?;
    Ok(to_1d(py, v))
}

#[pyfunction]
#[pyo3(signature = (qbits, codes, dim, starts = None, ends = None))]
fn score_binary<'py>(
    py: Python<'py>,
    qbits: PyReadonlyArray1<'py, u8>,
    codes: PyReadonlyArray2<'py, u8>,
    dim: usize,
    starts: Option<PyReadonlyArray1<'py, i64>>,
    ends: Option<PyReadonlyArray1<'py, i64>>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let n = codes.shape()[0];
    let r = ranges_of(starts, ends, n)?;
    let (qs, cs) = (contiguous(&qbits, "qbits")?, contiguous(&codes, "codes")?);
    let v = py
        .detach(|| score::score_binary(qs, cs, dim, &r))
        .map_err(err)?;
    Ok(to_1d(py, v))
}

/// Threads in the kernel pool.
#[pyfunction]
fn num_threads() -> usize {
    rayon::current_num_threads()
}

/// Size the kernel pool once, before the first kernel call. Returns False if it was already started.
#[pyfunction]
fn configure_threads(n: usize) -> bool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build_global()
        .is_ok()
}

/// CPU features the running machine offers (for the setup notebook / support tickets).
#[pyfunction]
fn cpu_features() -> Vec<&'static str> {
    #[allow(unused_mut)]
    let mut f: Vec<&'static str> = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        for (name, on) in [
            ("sse4.2", std::arch::is_x86_feature_detected!("sse4.2")),
            ("popcnt", std::arch::is_x86_feature_detected!("popcnt")),
            ("avx2", std::arch::is_x86_feature_detected!("avx2")),
            ("fma", std::arch::is_x86_feature_detected!("fma")),
            ("avx512f", std::arch::is_x86_feature_detected!("avx512f")),
            (
                "avx512vnni",
                std::arch::is_x86_feature_detected!("avx512vnni"),
            ),
        ] {
            if on {
                f.push(name);
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            f.push("neon");
        }
    }
    f
}

#[pymodule]
fn fabric_search_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(l2_normalize, m)?)?;
    m.add_function(wrap_pyfunction!(truncate, m)?)?;
    m.add_function(wrap_pyfunction!(assign_lists, m)?)?;
    m.add_function(wrap_pyfunction!(cluster_sums, m)?)?;
    m.add_function(wrap_pyfunction!(encode_bf16, m)?)?;
    m.add_function(wrap_pyfunction!(decode_bf16, m)?)?;
    m.add_function(wrap_pyfunction!(encode_f16, m)?)?;
    m.add_function(wrap_pyfunction!(decode_f16, m)?)?;
    m.add_function(wrap_pyfunction!(encode_int8, m)?)?;
    m.add_function(wrap_pyfunction!(decode_int8, m)?)?;
    m.add_function(wrap_pyfunction!(encode_binary, m)?)?;
    m.add_function(wrap_pyfunction!(score_f32, m)?)?;
    m.add_function(wrap_pyfunction!(score_half, m)?)?;
    m.add_function(wrap_pyfunction!(score_int8, m)?)?;
    m.add_function(wrap_pyfunction!(score_binary, m)?)?;
    m.add_function(wrap_pyfunction!(num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(configure_threads, m)?)?;
    m.add_function(wrap_pyfunction!(cpu_features, m)?)?;
    Ok(())
}
