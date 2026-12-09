//! Reading a generation: its events as they arrive, and what they add up to.
//!
//! What a generation receives comes through a channel with one reader. A reader that is
//! dropped closes the channel, which is how the generation learns that nothing waits for
//! the rest.

use futures_util::{stream, Stream, TryStreamExt};
use tokio::sync::mpsc;

use super::aggregate::CompletedGeneration;
use super::error::GenerateError;
use super::event::GenerateEvent;

/// One thing a generation received: an event, in the order the events arrived, or the
/// generation's failure, which is the last of a generation that fails.
pub type Received = Result<GenerateEvent, GenerateError>;

/// The generation's events, in the order they arrived. If the generation fails, that is
/// the last item.
pub fn events(
    received: mpsc::UnboundedReceiver<Received>,
) -> impl Stream<Item = Received> + Send + 'static {
    stream::unfold(Some(received), |received| async move {
        let mut received = received?;
        let Some(item) = received.recv().await else {
            return Some((Err(abandoned()), None));
        };
        let rest = (!is_last(&item)).then_some(received);
        Some((item, rest))
    })
}

/// Waits for the generation to end, and returns everything it returned. Fails for a
/// generation that did not run to its end.
pub async fn completed(
    received: mpsc::UnboundedReceiver<Received>,
) -> Result<CompletedGeneration, GenerateError> {
    let events: Vec<GenerateEvent> = events(received).try_collect().await?;
    CompletedGeneration::from_events(events)?.ok_or_else(abandoned)
}

/// The failure of a generation that stopped sending with no event that ends a
/// generation and no failure.
pub fn abandoned() -> GenerateError {
    GenerateError::Abandoned
}

/// Whether nothing follows `item`.
fn is_last(item: &Received) -> bool {
    matches!(item, Ok(GenerateEvent::OutputEnded(_)) | Err(_))
}

#[cfg(test)]
mod tests {
    use futures_util::StreamExt;

    use super::super::event::OutputTokenDelta;
    use super::super::tensor::tests::int32;
    use super::*;

    fn one_token() -> GenerateEvent {
        GenerateEvent::OutputTokenDelta(OutputTokenDelta {
            tokens: int32(&[1], &[7]),
            logprobs: None,
            topk_logprobs: None,
        })
    }

    /// A generation whose sender is gone without an end or a failure, as when its task
    /// panics, must fail for its reader. Read as the end of the events, it would hand
    /// the caller a truncated output as if it were whole.
    #[tokio::test]
    async fn events_that_stop_before_the_end_are_a_failure() {
        let (sender, received) = mpsc::unbounded_channel();
        sender.send(Ok(one_token())).unwrap();
        drop(sender);

        let read: Vec<_> = events(received).collect().await;

        let [Ok(GenerateEvent::OutputTokenDelta(_)), Err(error)] = &read[..] else {
            panic!("{read:?}");
        };
        assert!(matches!(error, GenerateError::Abandoned), "{error}");
    }
}
