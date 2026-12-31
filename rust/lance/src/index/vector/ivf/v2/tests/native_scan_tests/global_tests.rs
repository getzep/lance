// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use lance_core::cache::CacheTier;

fn session(coalesce: bool, factor: usize) -> Session {
    let mut options = RabitScanOptions::default();
    if let Ok(factor) = factor.try_into() {
        options = options.with_global_sign_pruning(factor);
    }
    if coalesce {
        options = options
            .with_coalesced_reads(4096, 1024.try_into().unwrap(), 2.try_into().unwrap())
            .unwrap();
    }
    Session::default().with_rabit_scan_factory(Arc::new(options))
}

async fn scan(dataset: &Dataset, key: &dyn Array, filter: &str, probes: usize) -> RecordBatch {
    dataset
        .scan()
        .with_row_id()
        .nearest("vector", key, 8)
        .unwrap()
        .nprobes(probes)
        .prefilter(true)
        .filter(filter)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap()
}

#[rstest]
#[case::l2_4(DistanceType::L2, 4)]
#[case::cosine_5(DistanceType::Cosine, 5)]
#[case::dot_4(DistanceType::Dot, 4)]
#[tokio::test]
async fn global_scan_evicts_and_preserves_scores(#[case] metric: DistanceType, #[case] bits: u8) {
    let dir = TempStrDir::default();
    let (dataset, batch) = native_fixture_with_params(dir.as_str(), false, metric, bits).await;
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    let key = batch["vector"].as_fixed_size_list().value(7);
    let truth = ground_truth(&dataset, "vector", key.as_ref(), 8, metric).await;
    let plain = open_with_session(dir.as_str(), session(false, 16)).await;
    let expected = scan(&plain, key.as_ref(), "true", 1).await;
    assert!(
        result_bits(&expected)
            .0
            .iter()
            .filter(|id| truth.contains(id))
            .count()
            >= 4
    );
    let merged = open_with_session(dir.as_str(), session(true, 16)).await;
    let index = merged
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let index = lazy_index(&index);
    assert!(!index.storage.resident_columns_enabled());
    let tier = |partition, plane| index.storage.plane_tier(partition, plane, &index.raw_cache);
    for part in 0..4 {
        assert_eq!(tier(part, 0).await, CacheTier::Absent);
    }
    let actual = scan(&merged, key.as_ref(), "true", 1).await;
    assert_eq!(result_bits(&actual), result_bits(&expected));
    for part in 0..4 {
        assert_eq!(tier(part, 0).await, CacheTier::Resident);
        assert_eq!(tier(part, 1).await, CacheTier::Absent);
    }
    merged.session().set_index_cache_capacity(0).unwrap();
    for part in 0..4 {
        assert_eq!(tier(part, 0).await, CacheTier::Absent);
    }
    assert_eq!(
        result_bits(&scan(&merged, key.as_ref(), "true", 1).await),
        result_bits(&expected)
    );
}

#[tokio::test]
async fn global_scan_filters_both_segments_before_pruning() {
    let dir = TempStrDir::default();
    let (mut dataset, batch) = native_fixture(dir.as_str()).await;
    let key = batch["vector"].as_fixed_size_list().value(7);
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    dataset.delete("i = 7").await.unwrap();
    assert_eq!(dataset.load_indices().await.unwrap().len(), 2);
    let merged = open_with_session(dir.as_str(), session(true, 2)).await;
    let none = scan(&merged, key.as_ref(), "i < 0", 1).await;
    assert_eq!(none.num_rows(), 0);
    let selected = scan(&merged, key.as_ref(), "i IN (1, 2, 3, 7)", 1).await;
    let values = selected["i"].as_primitive::<Int32Type>();
    assert_eq!(
        values.values().iter().copied().sorted().collect_vec(),
        vec![1, 1, 2, 2, 3, 3]
    );
    assert_eq!(result_bits(&selected).0.iter().unique().count(), 6);
}

#[rstest]
#[tokio::test]
async fn coalescing_alone_preserves_native_scores(#[values(1, 2, 3, 4, 5, 6, 7, 8, 9)] bits: u8) {
    let dir = TempStrDir::default();
    let (dataset, batch) =
        native_fixture_with_params(dir.as_str(), false, DistanceType::L2, bits).await;
    let merged = open_with_session(dir.as_str(), session(true, 0)).await;
    let key = batch["vector"].as_fixed_size_list().value(7);
    if bits == 1 {
        let global = open_with_session(dir.as_str(), session(true, 16)).await;
        assert_eq!(
            result_bits(&scan(&dataset, key.as_ref(), "true", 1).await),
            result_bits(&scan(&global, key.as_ref(), "true", 1).await)
        );
    }
    let stock = scan(&dataset, key.as_ref(), "true", 4).await;
    let actual = scan(&merged, key.as_ref(), "true", 4).await;
    assert_eq!(result_bits(&stock), result_bits(&actual));
    assert!(result_bits(&actual).0.contains(&7));
}
