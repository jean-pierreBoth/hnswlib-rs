use anndists::dist::DistL1;
use hnsw_rs::prelude::*;

fn graph_edges(index: &Hnsw<f32, DistL1>) -> Vec<(usize, Vec<Vec<(usize, u32)>>)> {
    let mut rows: Vec<_> = index
        .get_point_indexation()
        .into_iter()
        .map(|point| {
            let layers: Vec<Vec<_>> = point
                .get_neighborhood_id()
                .into_iter()
                .map(|neighbors| {
                    let mut edges: Vec<_> = neighbors
                        .into_iter()
                        .map(|n| (n.d_id, n.distance.to_bits()))
                        .collect();
                    edges.sort_unstable();
                    edges
                })
                .collect();
            (point.get_origin_id(), layers)
        })
        .collect();
    rows.sort_unstable_by_key(|row| row.0);
    rows
}

#[test]
fn delete_reinsert_and_static_roundtrip() {
    let mut h = Hnsw::<f32, DistL1>::new(8, 100, 16, 40, DistL1 {});
    for i in 0..80 {
        h.insert_slice((&[i as f32, (i % 7) as f32], i));
    }
    let highest = (&h.get_point_indexation())
        .into_iter()
        .max_by_key(|p| p.get_point_id().0)
        .unwrap();
    let high_id = highest.get_origin_id();
    let old_pid = highest.get_point_id();
    drop(highest);
    assert!(h.delete_merit(high_id, 32, 2).unwrap());
    assert!(!h.delete_merit(high_id, 32, 2).unwrap());
    assert!(h.get_point_indexation().get_point_data(&old_pid).is_none());
    assert_eq!(h.get_nb_point(), 79);
    assert_eq!((&h.get_point_indexation()).into_iter().count(), 79);
    for i in 0..20 {
        assert!(
            h.search(&[i as f32, (i % 7) as f32], 10, 32)
                .iter()
                .all(|n| n.d_id != high_id)
        );
    }
    h.insert_slice((&[123.0, 9.0], 800));
    assert_eq!(h.search(&[123.0, 9.0], 1, 32)[0].d_id, 800);
    let temp = tempfile::tempdir().unwrap();
    let name = h.file_dump(temp.path(), "merit").unwrap();
    let mut io = HnswIo::new(temp.path(), &name);
    let mut loaded: Hnsw<f32, DistL1> = io.load_hnsw().unwrap();
    assert_eq!(loaded.get_nb_point(), 80);
    assert_eq!(loaded.search(&[123.0, 9.0], 1, 32)[0].d_id, 800);
    assert!(
        (&loaded.get_point_indexation())
            .into_iter()
            .all(|p| p.get_origin_id() != high_id)
    );
    assert!(loaded.delete_merit(800, 32, 2).unwrap());
    assert!(
        loaded
            .search(&[123.0, 9.0], 10, 32)
            .iter()
            .all(|n| n.d_id != 800)
    );
}

#[test]
fn duplicate_ids_are_not_deleted_ambiguously() {
    let mut h = Hnsw::<f32, DistL1>::new(4, 10, 16, 16, DistL1 {});
    h.insert_slice((&[1.0], 7));
    h.insert_slice((&[2.0], 7));
    assert!(h.delete_merit(7, 8, 2).is_err());
    assert_eq!(h.get_nb_point(), 2);
}

#[test]
fn delete_everything_and_insert_again() {
    let mut h = Hnsw::<f32, DistL1>::new(4, 10, 8, 16, DistL1 {});
    for i in 0..10 {
        h.insert_slice((&[i as f32], i));
    }
    for i in 0..10 {
        assert!(h.delete_merit(i, 16, 2).unwrap());
    }
    assert_eq!(h.get_nb_point(), 0);
    assert!(h.search(&[1.0], 1, 16).is_empty());
    h.insert_slice((&[3.0], 99));
    assert_eq!(h.search(&[3.0], 1, 16)[0].d_id, 99);
}

#[test]
fn repeated_deletions_keep_static_roundtrip_search_results() {
    let mut h = Hnsw::<f32, DistL1>::new(12, 400, 16, 64, DistL1 {});
    for i in 0..300 {
        h.insert_slice((&[i as f32, (i * i % 53) as f32], i));
    }
    for i in (0..300).step_by(3) {
        assert!(h.delete_merit(i, 48, 2).unwrap());
    }
    let expected: Vec<Vec<usize>> = (0..30)
        .map(|i| {
            let mut ids: Vec<_> = h
                .search(&[i as f32 * 9.0, 4.0], 10, 64)
                .iter()
                .map(|n| n.d_id)
                .collect();
            ids.sort_unstable();
            ids
        })
        .collect();
    let temp = tempfile::tempdir().unwrap();
    let name = h.file_dump(temp.path(), "merit_many").unwrap();
    let mut io = HnswIo::new(temp.path(), &name);
    let loaded: Hnsw<f32, DistL1> = io.load_hnsw().unwrap();
    assert_eq!(loaded.get_nb_point(), 200);
    for (i, old) in expected.iter().enumerate() {
        let mut new: Vec<_> = loaded
            .search(&[i as f32 * 9.0, 4.0], 10, 64)
            .iter()
            .map(|n| n.d_id)
            .collect();
        new.sort_unstable();
        assert_eq!(&new, old);
        assert!(new.iter().all(|id| id % 3 != 0));
    }
}

#[test]
fn batch_repair_filters_deleted_nodes_and_survives_reload() {
    let mut h = Hnsw::<f32, DistL1>::new(12, 400, 16, 64, DistL1 {});
    for i in 0..300 {
        h.insert_slice((&[i as f32, (i * i % 53) as f32], i));
    }
    let mut ids: Vec<usize> = (0..300).step_by(3).collect();
    ids.extend([0, 999]);
    assert_eq!(h.delete_batch_merit(&ids, 48, 2).unwrap(), 100);
    assert_eq!(h.get_nb_point(), 200);
    for point in h.get_point_indexation() {
        for (layer, neighbors) in point.get_neighborhood_id().iter().enumerate() {
            let limit = if layer == 0 { 24 } else { 12 };
            assert!(neighbors.len() <= limit);
            assert!(
                neighbors
                    .iter()
                    .all(|n| n.d_id % 3 != 0 && n.d_id != point.get_origin_id())
            );
        }
    }
    for i in 0..30 {
        assert!(
            h.search(&[i as f32 * 9.0, 4.0], 10, 64)
                .iter()
                .all(|n| n.d_id % 3 != 0)
        );
    }
    h.insert_slice((&[777.0, 7.0], 777));
    assert_eq!(h.search(&[777.0, 7.0], 1, 64)[0].d_id, 777);
    let temp = tempfile::tempdir().unwrap();
    let name = h.file_dump(temp.path(), "batch").unwrap();
    let mut io = HnswIo::new(temp.path(), &name);
    let mut loaded: Hnsw<f32, DistL1> = io.load_hnsw().unwrap();
    assert_eq!(loaded.get_nb_point(), 201);
    assert_eq!(
        loaded.delete_batch_merit(&[777, 1, 1, 3], 48, 2).unwrap(),
        2
    );
    assert_eq!(loaded.get_nb_point(), 199);
    assert!(
        loaded
            .search(&[777.0, 7.0], 10, 64)
            .iter()
            .all(|n| n.d_id != 777)
    );
}

#[test]
fn batch_rejects_ambiguous_ids_before_deleting_any() {
    let mut h = Hnsw::<f32, DistL1>::new(4, 10, 16, 16, DistL1 {});
    assert_eq!(h.delete_batch_merit(&[], 8, 2).unwrap(), 0);
    h.insert_slice((&[0.0], 0));
    h.insert_slice((&[1.0], 7));
    h.insert_slice((&[2.0], 7));
    assert!(h.delete_batch_merit(&[0, 7], 8, 2).is_err());
    assert_eq!(h.get_nb_point(), 3);
}

#[test]
fn reinserting_a_deleted_external_id_does_not_revive_stale_edges() {
    let mut h = Hnsw::<f32, DistL1>::new(8, 100, 16, 40, DistL1 {});
    for i in 0..60 {
        h.insert_slice((&[i as f32], i));
    }
    assert!(h.delete_merit(7, 32, 2).unwrap());
    h.insert_slice((&[777.0], 7));
    assert_eq!(h.search(&[777.0], 1, 64)[0].d_id, 7);
    assert_eq!(h.delete_batch_merit(&[7], 32, 2).unwrap(), 1);
    assert!(h.search(&[7.0], 20, 64).iter().all(|n| n.d_id != 7));
}

#[test]
fn parallel_insert_after_batch_deletion() {
    for _ in 0..10 {
        let mut h = Hnsw::<f32, DistL1>::new(4, 512, 16, 32, DistL1 {});
        let points: Vec<Vec<f32>> = (0..512)
            .map(|i| vec![(i % 16) as f32, (i / 16) as f32 * 0.01])
            .collect();
        let initial: Vec<_> = points[..256]
            .iter()
            .enumerate()
            .map(|(i, p)| (p.as_slice(), i))
            .collect();
        h.parallel_insert_slice(&initial);
        assert_eq!(
            h.delete_batch_merit(&(0..32).collect::<Vec<_>>(), 16, 2)
                .unwrap(),
            32
        );
        let inserted: Vec<_> = points[256..]
            .iter()
            .enumerate()
            .map(|(i, p)| (p.as_slice(), i + 256))
            .collect();
        h.parallel_insert_slice(&inserted);
        assert_eq!(h.get_nb_point(), 480);
        assert!(h.search(&points[1], 10, 32).iter().all(|n| n.d_id >= 32));
    }
}

#[test]
fn batch_delete_on_mmap_reload_and_reinsert() {
    let mut h = Hnsw::<f32, DistL1>::new(8, 100, 16, 40, DistL1 {});
    for i in 0..60 {
        h.insert_slice((&[i as f32, (i % 11) as f32], i));
    }
    assert_eq!(h.delete_batch_merit(&[2, 4, 6], 32, 2).unwrap(), 3);
    let temp = tempfile::tempdir().unwrap();
    let name = h.file_dump(temp.path(), "mmap_batch").unwrap();
    let mut io = HnswIo::new(temp.path(), &name);
    io.set_options(ReloadOptions::default().set_mmap(true));
    let mut loaded: Hnsw<f32, DistL1> = io.load_hnsw().unwrap();
    assert_eq!(loaded.delete_batch_merit(&[5, 7, 9], 32, 2).unwrap(), 3);
    loaded.insert_slice((&[101.0, 21.0], 101));
    assert_eq!(loaded.search(&[101.0, 21.0], 1, 40)[0].d_id, 101);
    let name2 = loaded.file_dump(temp.path(), "mmap_updated").unwrap();
    let mut io2 = HnswIo::new(temp.path(), &name2);
    let reloaded: Hnsw<f32, DistL1> = io2.load_hnsw().unwrap();
    assert_eq!(reloaded.get_nb_point(), 55);
    assert_eq!(reloaded.search(&[101.0, 21.0], 1, 40)[0].d_id, 101);
}

#[test]
fn batch_delete_all_and_parallel_insert() {
    let mut h = Hnsw::<f32, DistL1>::new(8, 100, 16, 40, DistL1 {});
    for i in 0..80 {
        h.insert_slice((&[i as f32], i));
    }
    assert_eq!(
        h.delete_batch_merit(&(0..80).collect::<Vec<_>>(), 32, 2)
            .unwrap(),
        80
    );
    assert!(h.search(&[1.0], 1, 32).is_empty());
    let values: Vec<Vec<f32>> = (0..50).map(|i| vec![i as f32]).collect();
    let records: Vec<_> = values
        .iter()
        .enumerate()
        .map(|(i, v)| (v.as_slice(), i + 100))
        .collect();
    h.parallel_insert_slice(&records);
    assert_eq!(h.get_nb_point(), 50);
    assert_eq!(h.delete_batch_merit(&[100, 102, 104], 32, 2).unwrap(), 3);
    assert_eq!(h.get_nb_point(), 47);
    assert!(
        h.search(&[0.0], 10, 32)
            .iter()
            .all(|n| ![100, 102, 104].contains(&n.d_id))
    );
}

#[test]
fn one_and_eight_thread_repair_use_the_same_input_snapshot() {
    let h = Hnsw::<f32, DistL1>::new(12, 300, 16, 64, DistL1 {});
    for i in 0..240 {
        h.insert_slice((&[i as f32 * 3.0, (i * i % 53) as f32], i));
    }
    let dir = tempfile::tempdir().unwrap();
    let name = h.file_dump(dir.path(), "same_input").unwrap();
    drop(h);
    let mut io1 = HnswIo::new(dir.path(), &name);
    let mut io2 = HnswIo::new(dir.path(), &name);
    let mut a: Hnsw<f32, DistL1> = io1.load_hnsw().unwrap();
    let mut b: Hnsw<f32, DistL1> = io2.load_hnsw().unwrap();
    let ids: Vec<_> = (0..240).step_by(3).collect();
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let eight = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap();
    assert_eq!(
        one.install(|| a.delete_batch_merit(&ids, 48, 2)).unwrap(),
        ids.len()
    );
    assert_eq!(
        eight.install(|| b.delete_batch_merit(&ids, 48, 2)).unwrap(),
        ids.len()
    );
    assert_eq!(graph_edges(&a), graph_edges(&b));
    for index in [&a, &b] {
        assert_eq!(index.get_nb_point(), 160);
        for id in (1..240).filter(|i| i % 3 != 0).step_by(4) {
            let result = index.search(&[id as f32 * 3.0, (id * id % 53) as f32], 1, 128);
            assert_eq!(result[0].d_id, id);
        }
    }
}

#[test]
fn merit_repair_is_independent_of_insertion_keep_pruned_setting() {
    let h = Hnsw::<f32, DistL1>::new(8, 300, 16, 48, DistL1 {});
    for i in 0..240 {
        h.insert_slice((&[i as f32, (i * i % 53) as f32], i));
    }
    let dir = tempfile::tempdir().unwrap();
    let name = h.file_dump(dir.path(), "keep_pruned_input").unwrap();
    drop(h);
    let mut io1 = HnswIo::new(dir.path(), &name);
    let mut io2 = HnswIo::new(dir.path(), &name);
    let mut no_keep: Hnsw<f32, DistL1> = io1.load_hnsw().unwrap();
    let mut keep_for_insertion: Hnsw<f32, DistL1> = io2.load_hnsw().unwrap();
    keep_for_insertion.set_keeping_pruned(true);
    let ids: Vec<_> = (0..240).step_by(3).collect();
    assert_eq!(no_keep.delete_batch_merit(&ids, 32, 2).unwrap(), ids.len());
    assert_eq!(
        keep_for_insertion.delete_batch_merit(&ids, 32, 2).unwrap(),
        ids.len()
    );
    assert_eq!(graph_edges(&no_keep), graph_edges(&keep_for_insertion));
}
