// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use futures::{
    FutureExt, StreamExt, TryStreamExt,
    future::{BoxFuture, WeakShared},
    stream,
};
use lance_core::error::{CloneableError, CloneableResult};
use lance_core::utils::io_stats::IoStatsRecorder;
use lance_core::{Error, Result};
use lance_encoding::EncodingsIo;
use lance_io::scheduler::slice_request_bytes;
use tokio::sync::{Mutex, Semaphore};

use super::FileReader;

/// Limits shared by all readers bound to the same configuration.
#[derive(Clone, Debug)]
pub struct BoundedReads {
    gap: u64,
    max_bytes: u64,
    concurrency: usize,
    permits: Arc<Semaphore>,
}

impl BoundedReads {
    /// Merge ranges up to `gap` bytes apart. Split oversized reads, and
    /// submit at most `concurrency` spans of at most `max_bytes` each.
    ///
    /// ```
    /// use lance_file::reader::BoundedReads;
    /// let reads = BoundedReads::new(65536, 1048576.try_into().unwrap(), 8.try_into().unwrap()).unwrap();
    /// ```
    pub fn new(gap: u64, max_bytes: NonZeroUsize, concurrency: NonZeroUsize) -> Result<Self> {
        if concurrency.get() > Semaphore::MAX_PERMITS || max_bytes.get() > isize::MAX as usize {
            return Err(Error::invalid_input(format!(
                "unsupported read limits: max_bytes={max_bytes}, concurrency={concurrency}"
            )));
        }
        Ok(Self {
            gap,
            max_bytes: max_bytes.get() as u64,
            concurrency: concurrency.get(),
            permits: Arc::new(Semaphore::new(concurrency.get())),
        })
    }

    fn plan(&self, ranges: &[Range<u64>]) -> Result<Vec<Range<u64>>> {
        let mut spans: Vec<Range<u64>> = Vec::with_capacity(ranges.len());
        for range in ranges {
            if range.start > range.end || range.end - range.start > isize::MAX as u64 {
                return Err(Error::invalid_input(format!(
                    "invalid byte range {range:?}"
                )));
            }
            if range.is_empty() {
                continue;
            }
            let mut start = range.start;
            if let Some(last) = spans.last_mut() {
                let cap = last.start.saturating_add(self.max_bytes);
                let gap = start.saturating_sub(last.end);
                // Never split through a gap. Splitting there would read
                // unrelated bytes without eliminating a request.
                if gap == 0 || (gap <= self.gap && range.end <= cap) {
                    last.end = last.end.max(range.end.min(cap));
                    start = last.end;
                }
            }
            while start < range.end {
                let end = range.end.min(start.saturating_add(self.max_bytes));
                spans.push(start..end);
                start = end;
            }
        }
        Ok(spans)
    }
}

#[derive(Clone)]
struct BoundedIo {
    inner: Arc<dyn EncodingsIo>,
    reads: BoundedReads,
    pending: Arc<Mutex<Vec<Batch>>>,
}

impl std::fmt::Debug for BoundedIo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BoundedIo")
            .field("reads", &self.reads)
            .finish_non_exhaustive()
    }
}

impl FileReader {
    /// Apply shared limits to data requests without reopening the file.
    #[doc(hidden)]
    pub fn with_bounded_reads(&self, reads: &BoundedReads) -> Self {
        self.with_scheduler(Arc::new(BoundedIo {
            inner: self.core.scheduler.clone(),
            reads: reads.clone(),
            pending: Arc::default(),
        }))
    }
}

impl EncodingsIo for BoundedIo {
    fn scoped_io_stats(&self) -> Option<Arc<dyn IoStatsRecorder>> {
        self.inner.scoped_io_stats()
    }

    fn with_io_stats(&self, stats: Arc<dyn IoStatsRecorder>) -> Option<Arc<dyn EncodingsIo>> {
        Some(Arc::new(Self {
            inner: self.inner.with_io_stats(stats)?,
            ..self.clone()
        }))
    }

    fn with_bypass_backpressure(&self) -> Option<Arc<dyn EncodingsIo>> {
        Some(Arc::new(Self {
            inner: self.inner.with_bypass_backpressure()?,
            reads: self.reads.clone(),
            pending: Arc::default(),
        }))
    }

    fn io_buffer_size(&self) -> Option<u64> {
        self.inner.io_buffer_size()
    }

    fn coalesce_gap(&self) -> u64 {
        self.reads.gap
    }

    fn submit_request(
        &self,
        ranges: Vec<Range<u64>>,
        priority: u64,
    ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
        let io = self.clone();
        async move {
            let mut pending = io.pending.lock().await;
            // Charge each physical request to the query that issued it.
            let stats = io.scoped_io_stats();
            // Keep the matching future alive through registration, even
            // if its previous last waiter is cancelled concurrently.
            let mut current = None;
            pending.retain_mut(|batch| {
                let Some(future) = batch.future.upgrade() else {
                    return false;
                };
                if batch.matches(&stats) {
                    let offset = batch.ranges.len();
                    batch.ranges.extend_from_slice(&ranges);
                    batch.priority = batch.priority.min(priority);
                    current = Some((future, offset));
                }
                true
            });
            let (future, offset) = if let Some(existing) = current {
                existing
            } else {
                let reader = io.clone();
                let future = async move {
                    // Decoders run on separate tasks. Give adjacent partitions
                    // one timer tick to submit their column reads. The first
                    // waiter owns the deadline, so late arrivals cannot extend it.
                    tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                    CloneableResult::from(reader.flush().await.map(Arc::new))
                }
                .boxed()
                .shared();
                pending.push(Batch {
                    stats,
                    ranges: ranges.clone(),
                    priority,
                    future: future
                        .downgrade()
                        .ok_or_else(|| Error::internal("new read batch already completed"))?,
                });
                (future, 0)
            };
            drop(pending);
            let results = future.await.0.map_err(CloneableError::into_inner)?;
            Ok(results[offset..offset + ranges.len()].to_vec())
        }
        .boxed()
    }
}

// Readers for different files never share a batch. A weak handle lets
// cancellation of the last waiter drop the I/O and release its permits.
type BatchFuture = BoxFuture<'static, CloneableResult<Arc<Vec<Bytes>>>>;

struct Batch {
    stats: Option<Arc<dyn IoStatsRecorder>>,
    ranges: Vec<Range<u64>>,
    priority: u64,
    future: WeakShared<BatchFuture>,
}

impl Batch {
    fn matches(&self, stats: &Option<Arc<dyn IoStatsRecorder>>) -> bool {
        match (&self.stats, stats) {
            (Some(left), Some(right)) => Arc::ptr_eq(left, right),
            (None, None) => true,
            _ => false,
        }
    }
}

impl BoundedIo {
    async fn flush(&self) -> Result<Vec<Bytes>> {
        let stats = self.scoped_io_stats();
        let batch = {
            let mut pending = self.pending.lock().await;
            let position = pending
                .iter()
                .position(|batch| batch.matches(&stats))
                .ok_or_else(|| Error::internal("missing pending read batch"))?;
            pending.swap_remove(position)
        };
        let mut indexed: Vec<_> = batch.ranges.into_iter().enumerate().collect();
        indexed.sort_unstable_by_key(|(_, range)| range.start);
        let (positions, ranges): (Vec<_>, Vec<_>) = indexed.into_iter().unzip();
        let buffers = self.fetch(ranges, batch.priority).await?;
        let mut ordered = vec![Bytes::new(); positions.len()];
        for (position, bytes) in positions.into_iter().zip(buffers) {
            ordered[position] = bytes;
        }
        Ok(ordered)
    }

    async fn fetch(&self, ranges: Vec<Range<u64>>, priority: u64) -> Result<Vec<Bytes>> {
        let spans = self.reads.plan(&ranges)?;
        let buffers = stream::iter(spans.iter().cloned())
            .map(|span| {
                let io = self;
                async move {
                    let _permit = io
                        .reads
                        .permits
                        .acquire()
                        .await
                        .map_err(|e| Error::internal(e.to_string()))?;
                    let bytes = io.inner.submit_single(span.clone(), priority).await?;
                    if bytes.len() as u64 != span.end - span.start {
                        return Err(Error::io(format!("short range read for {span:?}")));
                    }
                    Ok(bytes)
                }
            })
            .buffered(self.reads.concurrency)
            .try_collect::<Vec<_>>()
            .await?;
        let mut result = slice_request_bytes(&ranges, &spans, buffers);
        // The scheduler stops after the last non-empty physical span.
        result.resize(ranges.len(), Bytes::new());
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Default, Debug, Clone)]
    struct CountingReader {
        stats: Option<Arc<dyn IoStatsRecorder>>,
        active: Arc<AtomicUsize>,
        peak: Arc<AtomicUsize>,
        reads: Arc<AtomicUsize>,
    }

    impl EncodingsIo for CountingReader {
        fn scoped_io_stats(&self) -> Option<Arc<dyn IoStatsRecorder>> {
            self.stats.clone()
        }

        fn with_io_stats(&self, stats: Arc<dyn IoStatsRecorder>) -> Option<Arc<dyn EncodingsIo>> {
            Some(Arc::new(Self {
                stats: Some(stats),
                ..self.clone()
            }))
        }

        fn submit_request(
            &self,
            ranges: Vec<Range<u64>>,
            _: u64,
        ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
            let state = self.clone();
            async move {
                assert_eq!(ranges.len(), 1);
                let range = ranges[0].clone();
                if let Some(stats) = &state.stats {
                    stats.record_request(&ranges);
                }
                assert!(range.end - range.start <= 8);
                state.reads.fetch_add(1, Ordering::Relaxed);
                let active = state.active.fetch_add(1, Ordering::Relaxed) + 1;
                state.peak.fetch_max(active, Ordering::Relaxed);
                tokio::task::yield_now().await;
                state.active.fetch_sub(1, Ordering::Relaxed);
                Ok(vec![Bytes::from_iter(range.map(|offset| offset as u8))])
            }
            .boxed()
        }
    }

    #[tokio::test]
    async fn coalesces_gaps_splits_large_ranges_and_limits_concurrent_readers() {
        let inner = Arc::new(CountingReader::default());
        let reads = BoundedReads::new(2, 8.try_into().unwrap(), 2.try_into().unwrap()).unwrap();
        let io = BoundedIo {
            inner: inner.clone(),
            reads,
            pending: Arc::default(),
        };
        let ranges = vec![0..2, 4..6, 5..7, 10..30, 13..25, 32..32];
        assert_eq!(
            io.reads.plan(&ranges).unwrap(),
            vec![0..7, 10..18, 18..26, 26..30]
        );
        let expected = ranges
            .iter()
            .map(|r| Bytes::from_iter(r.clone().map(|x| x as u8)))
            .collect::<Vec<_>>();
        let (a, b) = tokio::try_join!(
            io.submit_request(ranges.clone(), 0),
            io.clone().submit_request(ranges, 1)
        )
        .unwrap();
        assert_eq!(a, expected);
        assert_eq!(b, expected);
        assert_eq!(inner.reads.load(Ordering::Relaxed), 4);
        assert_eq!(inner.peak.load(Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn charges_each_scope_separately_after_cancellation() {
        #[derive(Debug, Default)]
        struct Counter(AtomicUsize);
        impl IoStatsRecorder for Counter {
            fn record_request(&self, ranges: &[Range<u64>]) {
                self.0.fetch_add(
                    ranges.iter().map(|r| (r.end - r.start) as usize).sum(),
                    Ordering::Relaxed,
                );
            }
        }
        let io = BoundedIo {
            inner: Arc::new(CountingReader::default()),
            reads: BoundedReads::new(8, 8.try_into().unwrap(), 1.try_into().unwrap()).unwrap(),
            pending: Arc::default(),
        };
        let first = Arc::new(Counter::default());
        let second = Arc::new(Counter::default());
        let a = io.with_io_stats(first.clone()).unwrap();
        let b = io.with_io_stats(second.clone()).unwrap();
        let mut cancelled = a.submit_single(0..8, 0);
        assert!(futures::poll!(&mut cancelled).is_pending());
        drop(cancelled);
        let (left, right) =
            tokio::try_join!(a.submit_single(2..5, 0), b.submit_single(3..7, 0)).unwrap();
        assert_eq!(left.as_ref(), &[2, 3, 4]);
        assert_eq!(right.as_ref(), &[3, 4, 5, 6]);
        assert_eq!(first.0.load(Ordering::Relaxed), 3);
        assert_eq!(second.0.load(Ordering::Relaxed), 4);
    }
}
