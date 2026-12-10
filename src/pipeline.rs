// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Au-Zone Technologies. All Rights Reserved.

//! Threaded inference pipeline.
//!
//! Preprocessing and inference run on their own threads and results are
//! handled by the caller, so consecutive frames overlap:
//!
//! ```text
//!  model-pre             model-infer              caller
//!  fill input N+2  ──▶   infer N+1 into a   ──▶   handle N, then
//!  in a free slot        pooled output set        recycle its outputs
//! ```
//!
//! Inputs and output sets move between threads by ownership. An input
//! returns to the pre thread once the engine has read it, and an output set
//! returns to the pool when the caller passes it to [`Pipeline::recycle`].
//! Every hand-off is bounded, so a busy pipeline makes the pre thread wait
//! for a free input instead of queueing frames.

use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    mpsc,
};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use log::error;

use crate::model::ModelError;
use crate::runtime::InferenceTiming;

/// An inference engine that reads one input and writes one output set.
pub trait Engine: Send + 'static {
    /// An input buffer the pre thread fills.
    type Input: Send + 'static;
    /// An output set the engine writes and the caller reads.
    type Output: Send + 'static;

    /// Run one inference from `input` into `output`.
    ///
    /// # Errors
    ///
    /// An error stops the pipeline.
    fn infer(
        &mut self,
        input: &Self::Input,
        output: &Self::Output,
    ) -> Result<InferenceTiming, ModelError>;
}

/// Result of asking the pre thread's callback to fill an input.
pub enum Prepare<F> {
    /// The input now holds the frame described by `F`.
    Frame(F),
    /// Nothing was written; the callback is called again with the same input.
    Skip,
    /// Stop the pipeline.
    Stop,
}

/// A frame whose outputs the engine has written.
pub struct Inferred<F, O> {
    /// What the pre thread's callback returned for this frame.
    pub frame: F,
    /// The output set holding the results; pass it back to
    /// [`Pipeline::recycle`] once read.
    pub outputs: O,
    /// Timing the engine reported.
    pub timing: InferenceTiming,
}

/// How long dropping a [`Pipeline`] waits for its threads before detaching
/// them.
const JOIN_TIMEOUT: Duration = Duration::from_secs(1);

/// How much earlier than strictly needed the pre thread starts a frame.
const PREPARE_MARGIN: Duration = Duration::from_millis(2);

/// Longest the pre thread delays a frame.
const MAX_PREPARE_DELAY: Duration = Duration::from_millis(200);

/// How often a delayed pre thread re-checks when its frame is needed.
const PREPARE_POLL: Duration = Duration::from_millis(2);

/// Moving average with weight 1/8 for the newest sample.
fn average(old: Option<Duration>, sample: Duration) -> Duration {
    match old {
        None => sample,
        Some(old) => (old * 7 + sample) / 8,
    }
}

/// The engine's work: when its current inference started, as nanoseconds
/// after an epoch plus one (zero while idle), the average inference time, and
/// how many prepared frames wait for it.
struct InFlight {
    epoch: Instant,
    since: AtomicU64,
    average_ns: AtomicU64,
    queued: AtomicUsize,
}

impl InFlight {
    fn new() -> Self {
        Self {
            epoch: Instant::now(),
            since: AtomicU64::new(0),
            average_ns: AtomicU64::new(0),
            queued: AtomicUsize::new(0),
        }
    }

    /// Time until the engine is expected to need another frame: the rest of
    /// its current inference plus one inference per queued frame. `None`
    /// before any inference has finished.
    fn needed_in(&self) -> Option<Duration> {
        let average = match self.average_ns.load(Ordering::SeqCst) {
            0 => return None,
            ns => Duration::from_nanos(ns),
        };
        let current = self
            .elapsed()
            .map_or(Duration::ZERO, |e| average.saturating_sub(e));
        let queued = self.queued.load(Ordering::SeqCst) as u32;
        Some(current + average * queued)
    }

    fn start(&self) {
        let now = self.epoch.elapsed().as_nanos() as u64;
        self.since.store(now + 1, Ordering::SeqCst);
    }

    fn finish(&self) {
        if let Some(took) = self.elapsed() {
            let old = match self.average_ns.load(Ordering::SeqCst) {
                0 => None,
                ns => Some(Duration::from_nanos(ns)),
            };
            let average = average(old, took).as_nanos() as u64;
            self.average_ns.store(average.max(1), Ordering::SeqCst);
        }
        self.since.store(0, Ordering::SeqCst);
    }

    fn elapsed(&self) -> Option<Duration> {
        match self.since.load(Ordering::SeqCst) {
            0 => None,
            since => Some(
                self.epoch
                    .elapsed()
                    .saturating_sub(Duration::from_nanos(since - 1)),
            ),
        }
    }
}

/// A running pipeline. Dropping it stops its threads and joins them, or
/// detaches those still running after one second, such as an inference that
/// is not returning.
pub struct Pipeline<F, O> {
    results: tokio::sync::mpsc::Receiver<Inferred<F, O>>,
    pool: Option<mpsc::Sender<O>>,
    stopping: Arc<AtomicBool>,
    in_flight: Arc<InFlight>,
    threads: Vec<JoinHandle<()>>,
}

impl<F: Send + 'static, O: Send + 'static> Pipeline<F, O> {
    /// Start the pre and infer threads.
    ///
    /// `prepare` runs on the pre thread and fills a free input with the next
    /// frame. `inputs` and `outputs` are the buffers the pipeline cycles.
    ///
    /// # Errors
    ///
    /// Returns an error if `inputs` or `outputs` is empty or a thread cannot
    /// be spawned.
    pub fn spawn<E, P>(
        engine: E,
        inputs: Vec<E::Input>,
        outputs: Vec<O>,
        prepare: P,
    ) -> std::io::Result<Self>
    where
        E: Engine<Output = O>,
        P: FnMut(&mut E::Input) -> Prepare<F> + Send + 'static,
    {
        if inputs.is_empty() || outputs.is_empty() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "a pipeline needs at least one input and one output set",
            ));
        }
        let (free_tx, free_rx) = mpsc::channel();
        for input in inputs {
            let _ = free_tx.send(input);
        }
        let (pool_tx, pool_rx) = mpsc::channel();
        for output in outputs {
            let _ = pool_tx.send(output);
        }
        let (prepared_tx, prepared_rx) = mpsc::sync_channel(1);
        let (results_tx, results_rx) = tokio::sync::mpsc::channel(1);
        let stopping = Arc::new(AtomicBool::new(false));
        let in_flight = Arc::new(InFlight::new());

        let pre_stopping = Arc::clone(&stopping);
        let pre_in_flight = Arc::clone(&in_flight);
        let pre = std::thread::Builder::new()
            .name("model-pre".into())
            .spawn(move || {
                pre_loop(
                    prepare,
                    &free_rx,
                    &prepared_tx,
                    &pre_stopping,
                    &pre_in_flight,
                )
            })?;
        let infer = std::thread::Builder::new()
            .name("model-infer".into())
            .spawn({
                let in_flight = Arc::clone(&in_flight);
                move || {
                    infer_loop(
                        engine,
                        &prepared_rx,
                        &free_tx,
                        &pool_rx,
                        &results_tx,
                        &in_flight,
                    )
                }
            })?;

        Ok(Self {
            results: results_rx,
            pool: Some(pool_tx),
            stopping,
            in_flight,
            threads: vec![pre, infer],
        })
    }

    /// The next inferred frame, or `None` once the pipeline has stopped.
    pub async fn recv(&mut self) -> Option<Inferred<F, O>> {
        self.results.recv().await
    }

    /// How long the engine has been running its current inference, or
    /// `None` while it is idle.
    pub fn inference_time(&self) -> Option<Duration> {
        self.in_flight.elapsed()
    }

    /// Return an output set to the pool.
    pub fn recycle(&self, outputs: O) {
        if let Some(pool) = &self.pool {
            let _ = pool.send(outputs);
        }
    }
}

impl<F, O> Drop for Pipeline<F, O> {
    fn drop(&mut self) {
        self.stopping.store(true, Ordering::SeqCst);
        self.results.close();
        self.pool = None;
        while self.results.try_recv().is_ok() {}
        let deadline = Instant::now() + JOIN_TIMEOUT;
        while self.threads.iter().any(|t| !t.is_finished()) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        for thread in self.threads.drain(..) {
            if thread.is_finished() {
                let _ = thread.join();
            }
        }
    }
}

/// Fills each free input with a frame, delaying the start until the engine
/// is expected to need the frame within one average preparation time.
fn pre_loop<F, I, P>(
    mut prepare: P,
    free: &mpsc::Receiver<I>,
    prepared: &mpsc::SyncSender<(F, I)>,
    stopping: &AtomicBool,
    in_flight: &InFlight,
) where
    P: FnMut(&mut I) -> Prepare<F>,
{
    let mut prepare_time: Option<Duration> = None;
    while let Ok(mut input) = free.recv() {
        if let Some(took) = prepare_time {
            let lead = took + PREPARE_MARGIN;
            let deadline = Instant::now() + MAX_PREPARE_DELAY;
            while let Some(needed) = in_flight.needed_in() {
                if needed <= lead || Instant::now() >= deadline || stopping.load(Ordering::SeqCst) {
                    break;
                }
                std::thread::sleep((needed - lead).min(PREPARE_POLL));
            }
        }
        let frame = loop {
            if stopping.load(Ordering::SeqCst) {
                return;
            }
            let start = Instant::now();
            match prepare(&mut input) {
                Prepare::Frame(frame) => {
                    prepare_time = Some(average(prepare_time, start.elapsed()));
                    break frame;
                }
                Prepare::Skip => {}
                Prepare::Stop => return,
            }
        };
        in_flight.queued.fetch_add(1, Ordering::SeqCst);
        if prepared.send((frame, input)).is_err() {
            return;
        }
    }
}

fn infer_loop<F, E: Engine>(
    mut engine: E,
    prepared: &mpsc::Receiver<(F, E::Input)>,
    free: &mpsc::Sender<E::Input>,
    pool: &mpsc::Receiver<E::Output>,
    results: &tokio::sync::mpsc::Sender<Inferred<F, E::Output>>,
    in_flight: &InFlight,
) {
    while let Ok((frame, input)) = prepared.recv() {
        let Ok(outputs) = pool.recv() else {
            return;
        };
        in_flight.start();
        in_flight.queued.fetch_sub(1, Ordering::SeqCst);
        let result = engine.infer(&input, &outputs);
        in_flight.finish();
        let _ = free.send(input);
        match result {
            Ok(timing) => {
                let inferred = Inferred {
                    frame,
                    outputs,
                    timing,
                };
                if results.blocking_send(inferred).is_err() {
                    return;
                }
            }
            Err(e) => {
                error!("Inference failed: {e:?}");
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelErrorKind;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;
    use std::time::{Duration, Instant};

    fn timing() -> InferenceTiming {
        InferenceTiming {
            input_time: Duration::ZERO,
            model_time: Duration::ZERO,
            output_time: Duration::ZERO,
        }
    }

    fn block_on<T>(f: impl std::future::Future<Output = T>) -> T {
        tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap()
            .block_on(f)
    }

    /// Input buffers hold the frame number written into them; output sets
    /// record which frame was inferred into them.
    struct Fake {
        delay: Duration,
        fail_at: Option<usize>,
        active: Arc<AtomicBool>,
    }

    impl Engine for Fake {
        type Input = usize;
        type Output = Arc<Mutex<Option<usize>>>;

        fn infer(
            &mut self,
            input: &usize,
            output: &Self::Output,
        ) -> Result<InferenceTiming, ModelError> {
            if self.fail_at == Some(*input) {
                return Err(ModelError::new(ModelErrorKind::Other, "fail".into()));
            }
            self.active.store(true, Ordering::SeqCst);
            std::thread::sleep(self.delay);
            self.active.store(false, Ordering::SeqCst);
            *output.lock().unwrap() = Some(*input);
            Ok(timing())
        }
    }

    fn outputs(n: usize) -> Vec<Arc<Mutex<Option<usize>>>> {
        (0..n).map(|_| Arc::new(Mutex::new(None))).collect()
    }

    fn fake(delay: Duration, fail_at: Option<usize>) -> (Fake, Arc<AtomicBool>) {
        let active = Arc::new(AtomicBool::new(false));
        (
            Fake {
                delay,
                fail_at,
                active: Arc::clone(&active),
            },
            active,
        )
    }

    /// A `prepare` callback producing frames `0..n`, then stopping.
    fn frames(n: usize) -> impl FnMut(&mut usize) -> Prepare<usize> + Send {
        let mut next = 0;
        move |input| {
            if next == n {
                return Prepare::Stop;
            }
            *input = next;
            next += 1;
            Prepare::Frame(*input)
        }
    }

    #[test]
    fn every_frame_is_delivered_in_order_with_its_outputs() {
        let (engine, _) = fake(Duration::from_millis(1), None);
        let mut pipeline = Pipeline::spawn(engine, vec![0, 0], outputs(3), frames(20)).unwrap();
        let seen = block_on(async {
            let mut seen = Vec::new();
            while let Some(r) = pipeline.recv().await {
                assert_eq!(*r.outputs.lock().unwrap(), Some(r.frame));
                seen.push(r.frame);
                pipeline.recycle(r.outputs);
            }
            seen
        });
        assert_eq!(seen, (0..20).collect::<Vec<_>>());
    }

    #[test]
    fn skipped_inputs_are_offered_again() {
        let (engine, _) = fake(Duration::ZERO, None);
        let mut calls = 0;
        let prepare = move |input: &mut usize| {
            calls += 1;
            match calls {
                1 | 2 => Prepare::Skip,
                3 => {
                    *input = 7;
                    Prepare::Frame(7)
                }
                _ => Prepare::Stop,
            }
        };
        let mut pipeline = Pipeline::spawn(engine, vec![0], outputs(1), prepare).unwrap();
        let frames = block_on(async {
            let mut v = Vec::new();
            while let Some(r) = pipeline.recv().await {
                v.push(r.frame);
                pipeline.recycle(r.outputs);
            }
            v
        });
        assert_eq!(frames, [7]);
    }

    #[test]
    fn preprocessing_overlaps_inference() {
        let (engine, active) = fake(Duration::from_millis(15), None);
        let overlapped = Arc::new(AtomicBool::new(false));
        let seen = Arc::clone(&overlapped);
        let mut next = 0;
        let prepare = move |input: &mut usize| {
            if next == 8 {
                return Prepare::Stop;
            }
            std::thread::sleep(Duration::from_millis(5));
            if active.load(Ordering::SeqCst) {
                seen.store(true, Ordering::SeqCst);
            }
            *input = next;
            next += 1;
            Prepare::Frame(*input)
        };
        let mut pipeline = Pipeline::spawn(engine, vec![0, 0], outputs(3), prepare).unwrap();
        block_on(async {
            while let Some(r) = pipeline.recv().await {
                pipeline.recycle(r.outputs);
            }
        });
        assert!(overlapped.load(Ordering::SeqCst));
    }

    #[test]
    fn unrecycled_outputs_hold_back_the_pre_thread() {
        let (engine, _) = fake(Duration::ZERO, None);
        let prepared = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&prepared);
        let mut next = 0;
        let prepare = move |input: &mut usize| {
            *input = next;
            next += 1;
            count.fetch_add(1, Ordering::SeqCst);
            Prepare::Frame(*input)
        };
        let mut pipeline = Pipeline::spawn(engine, vec![0, 0], outputs(1), prepare).unwrap();
        let first = block_on(pipeline.recv()).unwrap();
        std::thread::sleep(Duration::from_millis(50));
        // One input waits for an output set in the infer thread, the other
        // in the prepared channel; the pre thread then has no free input.
        assert!(prepared.load(Ordering::SeqCst) <= 3);
        pipeline.recycle(first.outputs);
        let second = block_on(pipeline.recv()).unwrap();
        assert_eq!(second.frame, 1);
        pipeline.recycle(second.outputs);
    }

    #[test]
    fn an_inference_error_stops_the_pipeline() {
        let (engine, _) = fake(Duration::ZERO, Some(3));
        let mut pipeline =
            Pipeline::spawn(engine, vec![0, 0], outputs(2), frames(usize::MAX)).unwrap();
        let frames = block_on(async {
            let mut v = Vec::new();
            while let Some(r) = pipeline.recv().await {
                v.push(r.frame);
                pipeline.recycle(r.outputs);
            }
            v
        });
        assert_eq!(frames, [0, 1, 2]);
    }

    #[test]
    fn dropping_a_running_pipeline_joins_its_threads() {
        let (engine, _) = fake(Duration::from_millis(1), None);
        let prepare = |_: &mut usize| {
            std::thread::sleep(Duration::from_millis(1));
            Prepare::<usize>::Skip
        };
        let pipeline = Pipeline::spawn(engine, vec![0, 0], outputs(2), prepare).unwrap();
        let start = Instant::now();
        drop(pipeline);
        assert!(start.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn a_stuck_inference_is_reported_and_does_not_block_drop() {
        let (engine, _) = fake(Duration::from_secs(3), None);
        let mut pipeline = Pipeline::spawn(engine, vec![0, 0], outputs(2), frames(1)).unwrap();
        let stalled = block_on(async {
            tokio::time::timeout(Duration::from_millis(200), pipeline.recv())
                .await
                .is_err()
        });
        assert!(stalled);
        assert!(pipeline.inference_time().unwrap() >= Duration::from_millis(150));
        let start = Instant::now();
        drop(pipeline);
        assert!(start.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn an_idle_engine_reports_no_inference_time() {
        let (engine, _) = fake(Duration::ZERO, None);
        let mut pipeline = Pipeline::spawn(engine, vec![0], outputs(1), frames(1)).unwrap();
        let r = block_on(pipeline.recv()).unwrap();
        pipeline.recycle(r.outputs);
        std::thread::sleep(Duration::from_millis(20));
        assert!(pipeline.inference_time().is_none());
    }

    /// Records when each frame finished preparing and when its inference
    /// started.
    struct Timed {
        delay: Duration,
        starts: Arc<Mutex<Vec<(usize, Instant)>>>,
    }

    impl Engine for Timed {
        type Input = usize;
        type Output = Arc<Mutex<Option<usize>>>;

        fn infer(
            &mut self,
            input: &usize,
            _output: &Self::Output,
        ) -> Result<InferenceTiming, ModelError> {
            self.starts.lock().unwrap().push((*input, Instant::now()));
            std::thread::sleep(self.delay);
            Ok(timing())
        }
    }

    #[test]
    fn frames_are_prepared_just_before_the_engine_needs_them() {
        let starts = Arc::new(Mutex::new(Vec::new()));
        let engine = Timed {
            delay: Duration::from_millis(40),
            starts: Arc::clone(&starts),
        };
        let ready = Arc::new(Mutex::new(Vec::new()));
        let ready_at = Arc::clone(&ready);
        let mut next = 0;
        let prepare = move |input: &mut usize| {
            if next == 12 {
                return Prepare::Stop;
            }
            std::thread::sleep(Duration::from_millis(5));
            *input = next;
            ready_at.lock().unwrap().push((next, Instant::now()));
            next += 1;
            Prepare::Frame(*input)
        };
        let mut pipeline = Pipeline::spawn(engine, vec![0, 0], outputs(3), prepare).unwrap();
        block_on(async {
            while let Some(r) = pipeline.recv().await {
                pipeline.recycle(r.outputs);
            }
        });
        let ready = ready.lock().unwrap();
        let starts = starts.lock().unwrap();
        let mut waits: Vec<Duration> = starts
            .iter()
            .skip(4)
            .map(|(frame, start)| {
                let (_, at) = ready.iter().find(|(f, _)| f == frame).unwrap();
                start.saturating_duration_since(*at)
            })
            .collect();
        waits.sort();
        let median = waits[waits.len() / 2];
        assert!(median < Duration::from_millis(20), "median wait {median:?}");
    }

    #[test]
    fn empty_buffers_are_rejected() {
        let (engine, _) = fake(Duration::ZERO, None);
        assert!(Pipeline::spawn(engine, Vec::new(), outputs(1), frames(1)).is_err());
    }
}
