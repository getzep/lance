// SPDX-License-Identifier: Apache-2.0
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Int8Array, RecordBatch, RecordBatchIterator, UInt32Array,
    cast::AsArray, types::UInt32Type,
};
use futures::{StreamExt, TryStreamExt, stream};
use lance::{
    Dataset, Result,
    dataset::{
        MergeInsertBuilder, WhenMatched, WriteParams,
        builder::DatasetBuilder,
        optimize::{CompactionOptions, compact_files},
    },
    index::{DatasetIndexExt, vector::VectorIndexParams},
};
use lance_arrow::FixedSizeListArrayExt;
use lance_index::{
    IndexType,
    optimize::OptimizeOptions,
    vector::{hnsw::builder::HnswBuildParams, ivf::IvfBuildParams},
};
use lance_io::{object_store::ObjectStoreParams, utils::tracking_store::IOTracker};
use lance_linalg::distance::DistanceType;
use serde_json::json;
use std::{collections::HashSet, env, io::Write, sync::Arc, time::Instant};

const DIM: usize = 256;
const K: usize = 128;

// SplitMix64. Disjoint streams for data, pivots, mutations and held-out queries.
fn bytes(seed: u64, rows: usize) -> Int8Array {
    let mut state = seed;
    Int8Array::from_iter_values((0..rows * DIM / 8).flat_map(|_| {
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        (z ^ (z >> 31)).to_le_bytes().map(|x| x as i8)
    }))
}

fn batch(start: usize, rows: usize, seed: u64) -> Result<RecordBatch> {
    let vectors = FixedSizeListArray::try_new_from_values(bytes(seed, rows), DIM as i32)?;
    Ok(RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(UInt32Array::from_iter_values(
                start as u32..(start + rows) as u32,
            )) as ArrayRef,
        ),
        ("vector", Arc::new(vectors) as ArrayRef),
    ])?)
}

// The Python runner reads one complete JSON record per line.
fn record(metric: serde_json::Value) -> Result<()> {
    writeln!(std::io::stdout().lock(), "{metric}")?;
    Ok(())
}

fn timing(op: &str, start: Instant) -> Result<()> {
    record(json!({"stage": op, "seconds": start.elapsed().as_secs_f64()}))
}

async fn build(uri: &str, n: usize, parts: usize) -> Result<()> {
    let schema = batch(0, 1, 1)?.schema();
    let batches = (0..n).step_by(16384).map(move |start| {
        batch(start, (n - start).min(16384), start as u64 + 1)
            .map_err(|e| arrow_schema::ArrowError::ExternalError(Box::new(e)))
    });
    let start = Instant::now();
    let mut ds = Dataset::write(
        RecordBatchIterator::new(batches, schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: (n / 4).max(1),
            ..Default::default()
        }),
    )
    .await?;
    timing("write", start)?;
    let start = Instant::now();
    let mut ivf = IvfBuildParams::new(parts);
    ivf.centroids = Some(Arc::new(FixedSizeListArray::try_new_from_values(
        bytes(0x100000000, parts),
        DIM as i32,
    )?));
    let params = VectorIndexParams::ivf_hnsw(
        DistanceType::Cosine,
        ivf,
        HnswBuildParams::default()
            .num_edges(32)
            .ef_construction(256),
    );
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vector_idx".into()),
        &params,
        true,
    )
    .await?;
    timing("build", start)
}

async fn search(
    ds: &Dataset,
    q: &Int8Array,
    parts: usize,
    ef: usize,
    check: bool,
) -> Result<Vec<u32>> {
    let mut scan = ds.scan();
    scan.project(&["id"])?
        .nearest("vector", q, K)?
        .distance_metric(DistanceType::Cosine);
    if ef == 0 {
        scan.use_index(false);
    } else {
        scan.fast_search().nprobes(parts).ef(ef);
        if check {
            let plan = scan.explain_plan(false).await?;
            assert!(
                plan.contains("ANN")
                    && !plan.contains("KNNVectorDistance")
                    && !plan.contains("UnionExec"),
                "{plan}"
            );
        }
    }
    let hits = scan.try_into_batch().await?;
    let ids = hits["id"].as_primitive::<UInt32Type>().values().to_vec();
    assert_eq!(ids.len(), K);
    assert_eq!(ids.iter().collect::<HashSet<_>>().len(), K);
    Ok(ids)
}

async fn one(uri: &str, q: &Int8Array, parts: usize, ef: usize) -> Result<(Vec<u32>, f64, usize)> {
    let tracker = Arc::new(IOTracker::default());
    let start = Instant::now();
    let ds = DatasetBuilder::from_uri(uri)
        // Each concurrent query owns its own cache. Avoid retaining 32 full indices.
        .with_index_cache_size_bytes(64 * 1024 * 1024)
        .with_metadata_cache_size_bytes(32 * 1024 * 1024)
        .with_store_params(ObjectStoreParams {
            object_store_wrapper: Some(tracker.clone()),
            ..Default::default()
        })
        .load()
        .await?;
    let hits = search(&ds, q, parts, ef, false).await?;
    let ms = start.elapsed().as_secs_f64() * 1000.;
    let stats = tracker.stats();
    assert!(
        !stats.requests.iter().any(|r| r.method == "get_ranges"),
        "cannot count coalesced ranges"
    );
    let gets = stats
        .requests
        .iter()
        .filter(|r| r.method == "get_opts")
        .count();
    if uri.starts_with("s3://") {
        assert!(gets > 0);
    }
    Ok((hits, ms, gets))
}
// Walk stored rows independently of the ANN plan and its deletion mask.
async fn verify_storage(ds: &Dataset, parts: usize, rows: usize, after_delete: bool) -> Result<()> {
    let deleted = bytes(0x300000000, 128);
    let mut removed: HashSet<_> = deleted.values().as_chunks::<DIM>().0.iter().collect();
    let original = bytes(1, 1);
    removed.insert(&original.values().as_chunks::<DIM>().0[0]);
    let mut stored = 0;
    for part in 0..parts {
        let mut batches = ds.read_index_partition("vector_idx", part, true).await?;
        while let Some(batch) = batches.try_next().await? {
            let vectors =
                batch[lance_index::vector::flat::storage::FLAT_COLUMN].as_fixed_size_list();
            assert_eq!(vectors.value_length() as usize, DIM);
            let values = vectors
                .values()
                .as_primitive::<arrow_array::types::Int8Type>();
            assert_eq!(values.len(), vectors.len() * DIM);
            if after_delete {
                assert!(
                    values
                        .values()
                        .as_chunks::<DIM>()
                        .0
                        .iter()
                        .all(|v| !removed.contains(v))
                );
            }
            stored += vectors.len();
        }
    }
    assert_eq!(stored, rows);
    record(json!({
        "stage": "verified_storage",
        "after_delete": after_delete,
        "index_rows": stored,
        "int8_bytes": stored * DIM
    }))
}

async fn measure(uri: &str, cache: &str, parts: usize, ef: usize, count: usize) -> Result<()> {
    let ds = Dataset::open(cache).await?;
    verify_storage(&ds, parts, ds.count_rows(None).await?, false).await?;
    let mut truth = Vec::with_capacity(count);
    for i in 0..count {
        let q = bytes(0x200000000 + i as u64, 1);
        truth.push((q.clone(), search(&ds, &q, parts, 0, false).await?));
    }
    search(&ds, &truth[0].0, parts, ef, true).await?;
    let mut passed = true;
    for (mode, path) in [("cold", uri), ("warm", cache)] {
        for concurrency in [1, 8, 32] {
            let start = Instant::now();
            let results: Vec<_> = stream::iter(truth.iter())
                .map(|(q, expected)| async move {
                    let (ids, ms, gets) = one(path, q, parts, ef).await?;
                    let matches = ids.iter().filter(|x| expected.contains(x)).count();
                    Ok::<_, lance::Error>((ms, matches, gets))
                })
                .buffer_unordered(concurrency)
                .try_collect()
                .await?;
            let qps = count as f64 / start.elapsed().as_secs_f64();
            let mut latencies: Vec<_> = results.iter().map(|r| r.0).collect();
            latencies.sort_by(f64::total_cmp);
            let p = |pct: usize| latencies[(count * pct).div_ceil(100) - 1];
            let recall = results.iter().map(|r| r.1).sum::<usize>() as f64 / (K * count) as f64;
            let gets = if mode == "cold" {
                results.iter().map(|r| r.2).sum::<usize>() as f64 / count as f64
            } else {
                0.
            };
            record(json!({
                "stage": mode,
                "concurrency": concurrency,
                "queries": count,
                "recall": recall,
                "p50_ms": p(50),
                "p95_ms": p(95),
                "p99_ms": p(99),
                "qps": qps,
                "s3_gets": gets,
                "samples_ms_hits_reads": results
            }))?;
            passed &= recall >= 0.995;
        }
    }
    record(json!({"stage": "recall_check", "passed": passed}))
}

async fn mutate(uri: &str, n: usize, parts: usize, ef: usize) -> Result<()> {
    let mut ds = Dataset::open(uri).await?;
    let append = batch(n, 128, 0x300000000)?;
    let start = Instant::now();
    ds.append(
        RecordBatchIterator::new([Ok(append.clone())], append.schema()),
        None,
    )
    .await?;
    ds.optimize_indices(&OptimizeOptions::append()).await?;
    timing("append_index_128", start)?;
    let appended = bytes(0x300000000, 1);
    assert_eq!(search(&ds, &appended, parts, ef, true).await?[0], n as u32);
    let start = Instant::now();
    let (updated, _) = MergeInsertBuilder::try_new(Arc::new(ds), vec!["id".into()])?
        .when_matched(WhenMatched::UpdateAll)
        .try_build()?
        .execute_batches(vec![batch(0, 1, 0x400000000)?])
        .await?;
    ds = (*updated).clone();
    ds.optimize_indices(&OptimizeOptions::append()).await?;
    timing("update_index_1", start)?;
    let replacement = bytes(0x400000000, 1);
    assert_eq!(search(&ds, &replacement, parts, ef, true).await?[0], 0);
    let start = Instant::now();
    ds.delete(&format!("id >= {n}")).await?;
    timing("delete_128", start)?;
    let start = Instant::now();
    compact_files(
        &mut ds,
        CompactionOptions {
            materialize_deletions_threshold: 0.,
            ..Default::default()
        },
        None,
    )
    .await?;
    timing("compact", start)?;
    let start = Instant::now();
    ds.cleanup_old_versions(chrono::Duration::zero(), Some(false), Some(true))
        .await?;
    timing("cleanup", start)?;
    let ds = Dataset::open(uri).await?;
    assert_eq!(ds.count_rows(None).await?, n);
    verify_storage(&ds, parts, n, true).await?;
    assert_eq!(
        ds.get_fragments()
            .iter()
            .map(|f| f.fast_physical_rows())
            .collect::<Result<Vec<_>>>()?
            .iter()
            .sum::<usize>(),
        n
    );
    assert_eq!(search(&ds, &replacement, parts, ef, true).await?[0], 0);
    assert!(
        search(&ds, &appended, parts, ef, true)
            .await?
            .iter()
            .all(|&id| id < n as u32)
    );
    Ok(())
}
#[tokio::main]
async fn main() -> Result<()> {
    let a: Vec<_> = env::args().collect();
    let uri = &a[2];
    let n = a[3].parse().unwrap();
    let parts = a[4].parse().unwrap();
    let ef = a[5].parse().unwrap();
    assert!(ef >= K && parts > 0 && n >= K);
    match a[1].as_str() {
        "build" => build(uri, n, parts).await,
        "measure" => measure(uri, &a[6], parts, ef, a[7].parse().unwrap()).await,
        "mutate" => mutate(uri, n, parts, ef).await,
        "verify" => verify_storage(&Dataset::open(uri).await?, parts, n, true).await,
        _ => panic!("expected build, measure, mutate or verify"),
    }
}
