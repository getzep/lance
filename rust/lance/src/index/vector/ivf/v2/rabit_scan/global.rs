// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::BinaryHeap;
use std::num::NonZeroUsize;
use std::sync::Arc;

use arrow_array::RecordBatch;
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::cache::CacheTier;
use lance_core::{Error, Result};
use lance_derive::async_trait;
use lance_file::reader::BoundedReads;
use lance_index::vector::ApproxMode;
use lance_index::vector::bq::storage::StagePruneCounts;
use lance_index::vector::graph::OrderedFloat;
use lance_index::vector::storage::{GatherPlan, IndexFileKey, OriginLatencyClass, PlaneSource};

use super::{RabitCacheLayout, RabitScan, RabitScanContext, RabitScanFactory, RabitSignPartition};

/// Opt-in native flat RaBitQ scan. Install with
/// [`Session::with_rabit_scan_factory`](crate::session::Session::with_rabit_scan_factory).
/// Sign entries use the session's index cache. A cache miss reads from the
/// index file on demand. Dropping the session releases its private cache.
///
/// ```
/// use std::{num::NonZeroUsize, sync::Arc};
/// use lance::index::vector::ivf::v2::rabit_scan::RabitScanOptions;
/// use lance::session::Session;
/// let options = RabitScanOptions::default()
///     .with_global_sign_pruning(NonZeroUsize::new(32).unwrap());
/// let session = Session::default().with_rabit_scan_factory(Arc::new(options));
/// ```
#[derive(Clone, Debug, Default)]
pub struct RabitScanOptions {
    sign_factor: Option<NonZeroUsize>,
    pub(in crate::index::vector::ivf::v2) reads: Option<BoundedReads>,
}

impl RabitScanOptions {
    /// Coalesce partition and survivor reads. The concurrency limit covers
    /// all indices opened with this configuration, including its clones.
    ///
    /// ```
    /// use lance::index::vector::ivf::v2::rabit_scan::RabitScanOptions;
    /// let options = RabitScanOptions::default()
    ///     .with_coalesced_reads(65536, 1048576.try_into().unwrap(), 8.try_into().unwrap()).unwrap();
    /// ```
    pub fn with_coalesced_reads(
        mut self,
        gap: u64,
        max_bytes: NonZeroUsize,
        concurrency: NonZeroUsize,
    ) -> Result<Self> {
        self.reads = Some(BoundedReads::new(gap, max_bytes, concurrency)?);
        Ok(self)
    }

    pub(crate) fn global_sign_scan(&self) -> bool {
        self.sign_factor.is_some()
    }

    /// Override centroid probe limits and keep up to `factor * k * refine_factor`
    /// rows per segment by their one-bit bounds. Larger values trade reads
    /// for recall. Range queries probe all partitions without truncating by
    /// sign rank, because the lower distance limit can exclude the nearest rows.
    pub fn with_global_sign_pruning(mut self, factor: NonZeroUsize) -> Self {
        self.sign_factor = Some(factor);
        self
    }
}

impl RabitScanFactory for RabitScanOptions {
    fn options(&self) -> Option<&Self> {
        Some(self)
    }

    fn create(&self, _: &IndexFileKey, _: OriginLatencyClass) -> Result<Arc<dyn RabitScan>> {
        Ok(Arc::new(self.clone()))
    }
}

async fn prepare(context: &Arc<RabitScanContext>, rank: usize) -> Result<RabitSignPartition> {
    let partition = context.partitions.value(rank) as usize;
    context
        .prepare_sign_partition(partition, context.centroid_distances.value(rank))
        .await?
        .ok_or_else(|| {
            Error::internal(format!(
                "missing RaBitQ sign bounds in partition {partition}"
            ))
        })
}

#[async_trait]
impl RabitScan for RabitScanOptions {
    fn cache_layout(&self) -> RabitCacheLayout {
        RabitCacheLayout::Planes
    }

    async fn search(&self, context: Arc<RabitScanContext>) -> Result<Option<RecordBatch>> {
        let Some(factor) = self.sign_factor else {
            return Ok(None);
        };
        let query = &context.query;
        if !context.has_raw_query_bounds()
            || query.approx_mode == ApproxMode::Fast
            || query.k == 0
            || query.lower_bound.is_some()
            || query.upper_bound.is_some()
            || context.metrics.read_budget().is_some()
        {
            return Ok(None);
        }
        context.pre_filter.wait_for_ready().await?;
        let limit = query
            .k
            .checked_mul(query.refine_factor.unwrap_or(1) as usize)
            .and_then(|k| k.checked_mul(factor.get()))
            .ok_or_else(|| Error::invalid_input("RaBitQ sign candidate count overflow"))?;

        // Keep offsets, not partition references. In particular a scan over
        // a cold file larger than the cache must not pin every sign entry.
        // Neighbors in the file can share a range read, even if their
        // centroids are far apart. Retain the original rank for tie breaks.
        let mut ranks: Vec<_> = context.probes.clone().collect();
        ranks.sort_unstable_by_key(|&rank| context.partitions.value(rank));
        let parallelism = 8;
        let mut signs = stream::iter(ranks.iter().copied())
            .map(|rank| {
                let context = context.clone();
                async move { Ok::<_, Error>((rank, prepare(&context, rank).await?)) }
            })
            .buffered(parallelism);
        let mut counts = vec![0; ranks.len()];
        let mut best = BinaryHeap::new();
        while let Some((rank, sign)) = signs.try_next().await? {
            counts[rank - context.probes.start] = sign.num_rows();
            for (offset, &bound) in sign.stage.lower_bounds.iter().enumerate() {
                if sign.accept.as_ref().is_some_and(|accept| !accept[offset]) {
                    continue;
                }
                // Break ties in probe and physical row order. An unknown
                // bound must remain eligible for full precision scoring.
                let bound = if bound.is_nan() {
                    f32::NEG_INFINITY
                } else {
                    bound
                };
                let candidate = (OrderedFloat(bound), rank, offset as u32);
                if best.len() < limit {
                    best.push(candidate);
                } else if let Some(mut worst) = best.peek_mut()
                    && candidate < *worst
                {
                    *worst = candidate;
                }
            }
        }
        let mut groups = vec![Vec::new(); context.probes.len()];
        for (_, rank, offset) in best {
            groups[rank - context.probes.start].push(offset);
        }
        drop(signs);
        // Feed the heap in file order regardless of I/O completion.
        let mut reads = stream::iter(ranks)
            .filter_map(|rank| {
                let i = rank - context.probes.start;
                let mut rows = std::mem::take(&mut groups[i]);
                if rows.is_empty() {
                    // The scorer records sign comparisons for the other partitions.
                    context.metrics.record_comparisons(counts[i]);
                }
                rows.sort_unstable();
                futures::future::ready((!rows.is_empty()).then_some((rank, rows)))
            })
            .map(|(rank, rows)| {
                let context = context.clone();
                async move {
                    let partition = context.partitions.value(rank) as usize;
                    let storage = context.storage();
                    let source = match storage.plane_tier(partition, 1, context.cache()).await {
                        CacheTier::Resident => PlaneSource::Resident,
                        CacheTier::Local | CacheTier::Absent => PlaneSource::Sparse,
                    };
                    let gather = storage.gather_rabit_ex_rows(
                        partition,
                        &rows,
                        GatherPlan {
                            planes: [source; 2],
                            origin_whole: [false; 2],
                        },
                        None,
                        context.cache(),
                        context.metrics.io_stats(),
                    );
                    let (sign, gathered) = tokio::try_join!(prepare(&context, rank), gather)?;
                    Ok::<_, Error>((sign, rows, gathered))
                }
            })
            .buffered(parallelism);
        let mut heap = BinaryHeap::new();
        while let Some((sign, rows, gathered)) = reads.try_next().await? {
            let counts = StagePruneCounts {
                candidates: rows.len(),
                ..Default::default()
            };
            context.score_rabit_survivors(&sign, &rows, counts, &gathered, &mut heap, |_| {})?;
        }
        context.finish(heap).map(Some)
    }
}
