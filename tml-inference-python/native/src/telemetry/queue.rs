//! Where a client's telemetry events wait to be reported: [`TelemetryQueue`].

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::Notify;

use super::TelemetryEvent;
use crate::dynamic_client_config::SharedDynamicClientConfig;
use crate::logging::{LogLevel, Logger};

/// Holds a client's telemetry events until they are reported: it bounds how many wait,
/// says when a flush of them is due and hands them out a batch at a time, by the limits
/// of the client's dynamic config. It makes no request.
pub struct TelemetryQueue {
    logger: Arc<dyn Logger>,
    /// Whether events are queued at all.
    enabled: bool,
    /// Sets the limits, which are read from it each time one applies.
    dynamic_config: SharedDynamicClientConfig,
    events: Mutex<VecDeque<TelemetryEvent>>,
    /// Wakes the wait for a flush to be due when an event is queued.
    queued: Notify,
}

impl TelemetryQueue {
    /// One whose limits are the `telemetry_` flags of `dynamic_config` as they are when
    /// each applies. One that is not `enabled` queues no event, so it never has any to
    /// report.
    pub fn new(
        logger: Arc<dyn Logger>,
        enabled: bool,
        dynamic_config: SharedDynamicClientConfig,
    ) -> Self {
        Self {
            logger,
            enabled,
            dynamic_config,
            events: Mutex::default(),
            queued: Notify::new(),
        }
    }

    /// Queues `event` for the next flush, unless a [`telemetry_max_batch_size`] of zero
    /// turns telemetry off. Never blocks.
    ///
    /// [`telemetry_max_batch_size`]: crate::dynamic_client_config::DynamicClientConfig::telemetry_max_batch_size
    pub fn push(&self, event: TelemetryEvent) {
        if !self.enabled {
            return;
        }
        let dynamic_config = self.dynamic_config.get_now();
        if dynamic_config.telemetry_max_batch_size == 0 {
            return;
        }
        let max_queue_size = dynamic_config.telemetry_max_queue_size;
        let mut events = self.events.lock().unwrap();
        if events.len() >= max_queue_size {
            drop(events);
            self.debug("the telemetry queue is full: dropping an event".to_owned());
            return;
        }
        events.push_back(event);
        drop(events);
        self.queued.notify_one();
    }

    /// Whether any event waits to be reported.
    pub fn has_events(&self) -> bool {
        !self.events.lock().unwrap().is_empty()
    }

    /// Waits until there is an event to report, then waits the [flush interval], so that
    /// the events that come meanwhile are reported together.
    ///
    /// [flush interval]: crate::dynamic_client_config::DynamicClientConfig::telemetry_flush_interval_sec
    pub async fn flush_due(&self) {
        while !self.has_events() {
            self.queued.notified().await;
        }
        let interval_sec = self.dynamic_config.get_now().telemetry_flush_interval_sec;
        tokio::time::sleep(Duration::from_secs(interval_sec)).await;
    }

    /// Takes the next events to report out of the queue, at most
    /// [`telemetry_max_batch_size`]. A batch size of zero turns telemetry off: this then
    /// drops the events queued before it did and takes none.
    ///
    /// [`telemetry_max_batch_size`]: crate::dynamic_client_config::DynamicClientConfig::telemetry_max_batch_size
    pub fn next_batch(&self) -> Vec<TelemetryEvent> {
        let max_batch_size = self.dynamic_config.get_now().telemetry_max_batch_size;
        let mut events = self.events.lock().unwrap();
        if max_batch_size == 0 {
            events.clear();
            return Vec::new();
        }
        let size = events.len().min(max_batch_size);
        events.drain(..size).collect()
    }

    fn debug(&self, message: String) {
        self.logger.log(LogLevel::Debug, message);
    }
}

#[cfg(test)]
mod tests {
    use tokio::time::Instant;

    use super::*;
    use crate::dynamic_client_config::DynamicClientConfig;
    use crate::logging::tests::discard;
    use crate::telemetry::test_event;

    /// Every failing generation reports an event, and a report for each would flood the
    /// API exactly when it is failing, so a flush is due only once an event has waited
    /// out the interval, with the events that came meanwhile.
    #[tokio::test(start_paused = true)]
    async fn a_flush_is_due_a_flush_interval_after_an_event_is_queued() {
        let queue = TelemetryQueue::new(discard(), true, SharedDynamicClientConfig::default());
        let flush_interval =
            Duration::from_secs(DynamicClientConfig::default().telemetry_flush_interval_sec);
        let started = Instant::now();

        let queued_later = async {
            tokio::time::sleep(flush_interval).await;
            queue.push(test_event());
        };
        tokio::join!(queue.flush_due(), queued_later);

        assert_eq!(started.elapsed(), flush_interval * 2);
    }

    /// The server changes these flags while its clients run. A queue that kept the
    /// limits it was made with would ignore them.
    #[test]
    fn a_config_replaced_after_the_queue_is_made_bounds_the_queue_and_its_batches() {
        let dynamic_config = SharedDynamicClientConfig::default();
        let queue = TelemetryQueue::new(discard(), true, dynamic_config.clone());
        dynamic_config.replace(DynamicClientConfig {
            telemetry_max_batch_size: 2,
            telemetry_max_queue_size: 3,
            ..DynamicClientConfig::default()
        });

        for _ in 0..4 {
            queue.push(test_event());
        }

        let batch_sizes = [
            queue.next_batch().len(),
            queue.next_batch().len(),
            queue.next_batch().len(),
        ];
        assert_eq!(batch_sizes, [2, 1, 0]);
    }

    /// This flag is how the server turns the telemetry of running clients off. A queue
    /// that kept taking events would hold them unsent for as long as its client lives.
    #[test]
    fn a_batch_size_of_zero_drops_the_queued_events_and_queues_no_more() {
        let dynamic_config = SharedDynamicClientConfig::default();
        let queue = TelemetryQueue::new(discard(), true, dynamic_config.clone());
        queue.push(test_event());
        dynamic_config.replace(DynamicClientConfig {
            telemetry_max_batch_size: 0,
            ..DynamicClientConfig::default()
        });

        assert!(queue.next_batch().is_empty());
        assert!(!queue.has_events());
        queue.push(test_event());
        assert!(!queue.has_events());
    }
}
