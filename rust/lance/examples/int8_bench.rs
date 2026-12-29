// SPDX-License-Identifier: Apache-2.0
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Int8Array, RecordBatch, RecordBatchIterator, UInt32Array,
    cast::AsArray, types::UInt32Type,
};
use arrow_select::concat::concat_batches;
use datafusion::physical_plan::display::DisplayableExecutionPlan;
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
use lance_datafusion::exec::{ExecutionSummaryCounts, collect_execution_metrics, execute_plan};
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

async fn search(ds: &Dataset, q: &Int8Array, parts: usize, ef: usize) -> Result<Vec<u32>> {
    let mut scan = ds.scan();
    scan.project(&["id"])?
        .nearest("vector", q, K)?
        .distance_metric(DistanceType::Cosine);
    if ef == 0 {
        scan.use_index(false);
    } else {
        scan.fast_search().nprobes(parts).ef(ef);
    }
    let plan = scan.create_plan().await?;
    let description = DisplayableExecutionPlan::new(plan.as_ref())
        .indent(false)
        .to_string();
    assert_eq!(description.contains("ANN"), ef != 0, "{description}");
    assert_eq!(
        description.contains("KNNVectorDistance"),
        ef == 0,
        "{description}"
    );
    assert!(!description.contains("UnionExec"), "{description}");
    let stream = execute_plan(plan.clone(), Default::default())?;
    let schema = stream.schema();
    let batches = stream.try_collect::<Vec<_>>().await?;
    let hits = concat_batches(&schema, &batches)?;
    let mut stats = ExecutionSummaryCounts::default();
    collect_execution_metrics(plan.as_ref(), &mut stats);
    assert_eq!(stats.index_comparisons > 0, ef != 0, "{stats:?}");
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
    let hits = search(&ds, q, parts, ef).await?;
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

// Check the first exact result with a separate signed integer implementation.
// The query norm is constant, so it cancels when ranking by cosine.
fn reference_ids(rows: usize, query: &Int8Array) -> Vec<u32> {
    let mut scores = Vec::with_capacity(rows);
    for start in (0..rows).step_by(16384) {
        let batch = bytes(start as u64 + 1, (rows - start).min(16384));
        for (offset, row) in batch.values().as_chunks::<DIM>().0.iter().enumerate() {
            let mut dot = 0_i32;
            let mut squared = 0_i32;
            for (&x, &y) in row.iter().zip(query.values()) {
                dot += i32::from(x) * i32::from(y);
                squared += i32::from(x).pow(2);
            }
            scores.push((
                f64::from(dot) / f64::from(squared).sqrt(),
                (start + offset) as u32,
            ));
        }
    }
    scores.select_nth_unstable_by(K - 1, |a, b| b.0.total_cmp(&a.0));
    scores[..K].iter().map(|s| s.1).collect()
}

async fn measure(uri: &str, cache: &str, parts: usize, ef: usize, count: usize) -> Result<()> {
    let ds = Dataset::open(cache).await?;
    let rows = ds.count_rows(None).await?;
    verify_storage(&ds, parts, rows, false).await?;
    let mut truth = Vec::with_capacity(count);
    for i in 0..count {
        let q = bytes(0x200000000 + i as u64, 1);
        let ids = search(&ds, &q, parts, 0).await?;
        if i == 0 {
            assert!(reference_ids(rows, &q).iter().all(|id| ids.contains(id)));
            record(json!({"stage":"independent_exact","matches":K}))?;
        }
        truth.push((q, ids));
    }
    search(&ds, &truth[0].0, parts, ef).await?;
    let mut passed = true;
    for (mode, path) in [("cold", uri), ("warm", cache)] {
        for concurrency in [1, 8, 32] {
            let start = Instant::now();
            let results: Vec<_> = stream::iter(truth.iter().enumerate())
                .map(|(query_id, (q, expected))| async move {
                    let result = one(path, q, parts, ef).await;
                    if result.is_err() {
                        record(json!({"stage":"failed_query","mode":mode,"concurrency":concurrency,"query":query_id}))?;
                    }
                    let (ids, ms, gets) = result?;
                    let matches = ids.iter().filter(|x| expected.contains(x)).count();
                    record(json!({"stage":"query","mode":mode,"concurrency":concurrency,
                        "query":query_id,"ms":ms,"hits":matches,"reads":gets}))?;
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

async fn check_change(
    ds: &Dataset,
    expected: RecordBatch,
    parts: usize,
    ef: usize,
    stage: &str,
) -> Result<()> {
    let start = expected["id"].as_primitive::<UInt32Type>().value(0);
    let end = start as usize + expected.num_rows();
    let mut scan = ds.scan();
    scan.filter(&format!("id >= {start} AND id < {end}"))?;
    let actual = scan.try_into_batch().await?;
    assert_eq!(actual.num_rows(), expected.num_rows());
    let vectors = expected["vector"].as_fixed_size_list();
    let mut seen = HashSet::new();
    for (i, &id) in actual["id"]
        .as_primitive::<UInt32Type>()
        .values()
        .iter()
        .enumerate()
    {
        assert!(seen.insert(id));
        let vector = actual["vector"].as_fixed_size_list().value(i);
        assert_eq!(&vector, &vectors.value((id - start) as usize));
    }
    let key = vectors.value(0);
    let q = key.as_primitive::<arrow_array::types::Int8Type>();
    let ids = search(ds, q, parts, ef).await?;
    assert_eq!(ids[0], start);
    let exact = search(ds, q, parts, 0).await?;
    let matches = ids.iter().filter(|v| exact.contains(v)).count();
    // The self-query checks visibility. Score recall separately on held-out queries.
    let mut hits = 0;
    for i in 0..3 {
        let q = bytes(0x200000000 + i, 1);
        let truth = search(ds, &q, parts, 0).await?;
        let found = search(ds, &q, parts, ef).await?;
        hits += found.iter().filter(|id| truth.contains(id)).count();
    }
    let recall = hits as f64 / (3 * K) as f64;
    record(
        json!({"stage":stage,"checked_rows":actual.num_rows(),"self_query_hits":matches,
        "queries":3,"recall":recall}),
    )?;
    assert!(recall >= 0.995);
    Ok(())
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
    assert_eq!(ds.count_rows(None).await?, n + 128);
    check_change(&ds, append, parts, ef, "after_append").await?;
    let start = Instant::now();
    let (updated, _) = MergeInsertBuilder::try_new(Arc::new(ds), vec!["id".into()])?
        .when_matched(WhenMatched::UpdateAll)
        .try_build()?
        .execute_batches(vec![batch(0, 1, 0x400000000)?])
        .await?;
    ds = (*updated).clone();
    ds.optimize_indices(&OptimizeOptions::append()).await?;
    timing("update_index_1", start)?;
    assert_eq!(ds.count_rows(None).await?, n + 128);
    let replacement = batch(0, 1, 0x400000000)?;
    check_change(&ds, replacement.clone(), parts, ef, "after_update").await?;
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
    check_change(&ds, replacement, parts, ef, "after_compact").await?;
    let mut live = Vec::new();
    for fragment in ds.get_fragments() {
        for file in &fragment.metadata().files {
            live.push(format!("data/{}", file.path));
        }
    }
    for index in ds.load_indices().await?.iter() {
        for name in ["index.idx", "auxiliary.idx"] {
            live.push(format!("_indices/{}/{name}", index.uuid));
        }
    }
    record(json!({"stage": "live_objects", "keys":live}))?;
    assert!(
        search(&ds, &appended, parts, ef)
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
