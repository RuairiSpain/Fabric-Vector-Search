//! Quick wall-clock check of the kernels without Python:
//!     cargo run --release -p fvx-core --example kernels -- 200000 384 1024
//! Arguments: rows dim nlist (defaults 100000 384 512).

use fvx_core::{
    assign::assign, codec, normalize::l2_normalize_inplace, score, sums::cluster_sums, Metric,
};
use std::time::Instant;

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let n = *args.first().unwrap_or(&100_000);
    let d = *args.get(1).unwrap_or(&384);
    let k = *args.get(2).unwrap_or(&512);
    let mut seed = 42u64;
    let mut x: Vec<f32> = (0..n * d).map(|_| lcg(&mut seed)).collect();
    let mut c: Vec<f32> = (0..k * d).map(|_| lcg(&mut seed)).collect();
    println!(
        "rows={n} dim={d} nlist={k} threads={}",
        rayon::current_num_threads()
    );

    let t = Instant::now();
    l2_normalize_inplace(&mut x, d, 1e-12).unwrap();
    l2_normalize_inplace(&mut c, d, 1e-12).unwrap();
    println!("normalize      {:>8.3}s", t.elapsed().as_secs_f64());

    let t = Instant::now();
    let a = assign(&x, &c, d, Metric::Cosine, 1).unwrap();
    println!("assign         {:>8.3}s", t.elapsed().as_secs_f64());

    let t = Instant::now();
    let _ = cluster_sums(&a.labels, &x, d, k).unwrap();
    println!("cluster_sums   {:>8.3}s", t.elapsed().as_secs_f64());

    let t = Instant::now();
    let bf = codec::encode_bf16(&x);
    println!("encode bf16    {:>8.3}s", t.elapsed().as_secs_f64());

    let mid = vec![0.0f32; d];
    let scale = vec![1.0f32 / 127.0; d];
    let t = Instant::now();
    let i8c = codec::encode_int8(&x, d, &mid, &scale).unwrap();
    println!("encode int8    {:>8.3}s", t.elapsed().as_secs_f64());

    let q = &x[..d];
    let all = [(0usize, n)];
    type Job<'a> = Box<dyn Fn() -> Vec<f32> + 'a>;
    let jobs: Vec<(&str, Job)> = vec![
        (
            "scan float32",
            Box::new(|| score::score_f32(q, &x, d, &all).unwrap()),
        ),
        (
            "scan bf16",
            Box::new(|| score::score_half(q, &bf, d, "bfloat16", &all).unwrap()),
        ),
        (
            "scan int8",
            Box::new(|| score::score_int8(q, &i8c, d, &mid, &scale, &all).unwrap()),
        ),
    ];
    for (name, f) in jobs {
        let t = Instant::now();
        let s = f();
        println!(
            "{name:<14} {:>8.3}s ({} rows)",
            t.elapsed().as_secs_f64(),
            s.len()
        );
    }
}
