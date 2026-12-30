//! Fashion-MNIST deletion quality against a fresh survivor-only rebuild.
use anndists::dist::DistL2;
use hnsw_rs::prelude::*;
use rayon::prelude::*;
use std::time::Instant;
mod utils;
use utils::annhdf5::AnnBenchmarkData;

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn build(
    data: &[(Vec<f32>, usize)],
    deleted: &[bool],
    m: usize,
    build_ef: usize,
) -> (Hnsw<'static, f32, DistL2>, f64) {
    let start = Instant::now();
    let h = Hnsw::new(m, data.len(), 16, build_ef, DistL2 {});
    let records: Vec<_> = data
        .iter()
        .filter(|(_, id)| !deleted[*id])
        .map(|(v, id)| (v.as_slice(), *id))
        .collect();
    h.parallel_insert_slice(&records);
    (h, start.elapsed().as_secs_f64())
}

fn measure(
    h: &Hnsw<f32, DistL2>,
    data: &AnnBenchmarkData,
    deleted: &[bool],
    ef: usize,
) -> (f64, f64) {
    let start = Instant::now();
    let answers: Vec<_> = data
        .test_data
        .par_iter()
        .map(|query| h.search(query, 10, ef))
        .collect();
    let secs = start.elapsed().as_secs_f64();
    let mut hits = 0usize;
    for (query, result) in answers.iter().enumerate() {
        let survivor: Vec<_> = (0..data.test_neighbours.ncols())
            .filter(|&j| !deleted[data.test_neighbours[(query, j)] as usize])
            .take(10)
            .collect();
        assert_eq!(
            survivor.len(),
            10,
            "top-100 ground truth insufficient; recompute exact ground truth"
        );
        let cutoff = data.test_distances[(query, survivor[9])];
        hits += result
            .iter()
            .filter(|n| !deleted[n.d_id] && n.distance <= cutoff + 1e-5 * cutoff.max(1.0))
            .count();
        assert!(result.iter().all(|n| !deleted[n.d_id]));
    }
    (
        hits as f64 / (10 * answers.len()) as f64,
        answers.len() as f64 / secs,
    )
}

fn measure_scaling(data: &AnnBenchmarkData, order: &[usize], m: usize, build_ef: usize) {
    let n = data.train_data.len();
    let count = n / 20;
    let mut deleted = vec![false; n];
    for &id in &order[..count] {
        deleted[id] = true;
    }
    let (original, build_s) = build(&data.train_data, &vec![false; n], m, build_ef);
    let dir = tempfile::tempdir().unwrap();
    let name = original.file_dump(dir.path(), "original").unwrap();
    drop(original);
    let mut io1 = HnswIo::new(dir.path(), &name);
    let mut io2 = HnswIo::new(dir.path(), &name);
    let mut single: Hnsw<f32, DistL2> = io1.load_hnsw().unwrap();
    let mut parallel: Hnsw<f32, DistL2> = io2.load_hnsw().unwrap();
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let many = rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build()
        .unwrap();
    let start = Instant::now();
    assert_eq!(
        one.install(|| single.delete_batch_merit(&order[..count], 2 * m, 2))
            .unwrap(),
        count
    );
    let single_s = start.elapsed().as_secs_f64();
    let start = Instant::now();
    assert_eq!(
        many.install(|| parallel.delete_batch_merit(&order[..count], 2 * m, 2))
            .unwrap(),
        count
    );
    let parallel_s = start.elapsed().as_secs_f64();
    eprintln!(
        "Same-graph scaling: M={m}, deleted={count}, build={build_s:.3}s, 1-thread={single_s:.3}s, 16-thread={parallel_s:.3}s, speedup={:.2}x",
        single_s / parallel_s
    );
    for ef in [32, 64, 128, 256] {
        let (a, _) = measure(&single, data, &deleted, ef);
        let (b, _) = measure(&parallel, data, &deleted, ef);
        println!("ef={ef}, one_thread_recall={a:.6}, sixteen_thread_recall={b:.6}");
    }
}

fn main() {
    let path = std::env::args().nth(1).expect("usage: cargo run --release --example merit_fashion -- /path/fashion-mnist-784-euclidean.hdf5");
    let m: usize = std::env::args()
        .nth(2)
        .map(|v| v.parse().expect("invalid M"))
        .unwrap_or(32);
    let build_ef: usize = std::env::args()
        .nth(3)
        .map(|v| v.parse().expect("invalid build ef"))
        .unwrap_or(128);
    assert!((2..=255).contains(&m) && build_ef > 0);
    eprintln!(
        "M={m}, ef_construction={build_ef}, repair_beam={}, repair_degree=2, rayon_threads={}",
        2 * m,
        rayon::current_num_threads()
    );
    let data = AnnBenchmarkData::new(path).unwrap();
    let n = data.train_data.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by_key(|&i| mix(i as u64 + 2026));
    if std::env::args().nth(4).as_deref() == Some("scaling") {
        measure_scaling(&data, &order, m, build_ef);
        return;
    }
    println!(
        "fraction,deleted,initial_build_s,delete_s,rebuild_s,ef,updated_recall,rebuild_recall,updated_qps,rebuild_qps"
    );
    for count in [n / 1000, n / 20] {
        let mut deleted = vec![false; n];
        for &id in order.iter().take(count) {
            deleted[id] = true;
        }
        let (mut updated, build_time) = build(&data.train_data, &vec![false; n], m, build_ef);
        eprintln!(
            "delete={count}: original level distribution {:?}",
            (0..16)
                .map(|l| updated.get_point_indexation().get_layer_nb_point(l))
                .collect::<Vec<_>>()
        );
        for ef in [32, 64, 128, 256] {
            let (recall, qps) = measure(&updated, &data, &vec![false; n], ef);
            eprintln!("delete={count}: before ef={ef} recall={recall:.6} qps={qps:.1}");
        }
        let start = Instant::now();
        assert_eq!(
            updated
                .delete_batch_merit(&order[..count], 2 * m, 2)
                .unwrap(),
            count
        );
        let delete_time = start.elapsed().as_secs_f64();
        let (rebuild, rebuild_time) = build(&data.train_data, &deleted, m, build_ef);
        for ef in [32, 64, 128, 256] {
            let (ur, uq) = measure(&updated, &data, &deleted, ef);
            let (rr, rq) = measure(&rebuild, &data, &deleted, ef);
            println!(
                "{:.4},{},{:.3},{:.3},{:.3},{},{:.6},{:.6},{:.1},{:.1}",
                count as f64 / n as f64,
                count,
                build_time,
                delete_time,
                rebuild_time,
                ef,
                ur,
                rr,
                uq,
                rq
            );
        }
    }
}
