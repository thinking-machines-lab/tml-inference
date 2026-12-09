//! A generation's whole results, put together from its events: [`PrefillResponse`],
//! [`OutputResponse`] and [`CompletedGeneration`].

use bytes::Bytes;

use super::error::GenerateError;
use super::event::{
    GenerateEvent, OutputTokenDelta, PrefillResponse, PromptUsage, StopReason, TokenLogprobs,
};
use super::tensor::{concat_rows, InvalidTensor, TensorData, TensorDtype};

/// Everything a generation that ran to its end returned.
#[derive(Debug, Clone, PartialEq)]
pub struct CompletedGeneration {
    pub prefill: PrefillResponse,
    pub output: OutputResponse,
    pub stop_reason: StopReason,
    pub usage: GenerateUsage,
    /// What the server's logs know the generation by.
    pub debug_id: String,
}

/// What a generation is billed by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenerateUsage {
    pub prompt: PromptUsage,
}

/// The tokens a generation sampled.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputResponse {
    pub tokens: TensorData,
    /// `None` unless the request asked for logprobs.
    pub logprobs: Option<TensorData>,
    /// The most likely tokens at each output position, if the request asked for them.
    pub topk_logprobs: Option<TokenLogprobs>,
}

impl CompletedGeneration {
    /// What all the events of a generation add up to. `None` unless the event that ends
    /// a generation is among `events`.
    ///
    /// Fails for a generation that ended without its `debug_id` or its usage, which the
    /// server reports for every generation that runs to its end.
    pub fn from_events(events: Vec<GenerateEvent>) -> Result<Option<Self>, GenerateError> {
        let mut debug_id = None;
        let mut prompt_usage = None;
        let mut prefill = None;
        let mut deltas = Vec::new();
        let mut stop_reason = None;
        for event in events {
            match event {
                GenerateEvent::GenerationStarted(started) => debug_id = Some(started.debug_id),
                GenerateEvent::PromptUsage(usage) => prompt_usage = Some(usage),
                GenerateEvent::PrefillResponse(response) => prefill = Some(response),
                GenerateEvent::OutputTokenDelta(delta) => deltas.push(delta),
                GenerateEvent::OutputEnded(ended) => stop_reason = Some(ended.stop_reason),
                // Adds nothing that this SDK knows how to return.
                GenerateEvent::Unrecognized(_) => {}
            }
        }
        let Some(stop_reason) = stop_reason else {
            return Ok(None);
        };
        let debug_id = debug_id.ok_or_else(|| ended_without("debug_id"))?;
        let prompt = prompt_usage.ok_or_else(|| ended_without("usage"))?;
        Ok(Some(Self {
            prefill: prefill.unwrap_or_default(),
            output: OutputResponse::from_deltas(deltas).map_err(invalid_tensor)?,
            stop_reason,
            usage: GenerateUsage { prompt },
            debug_id,
        }))
    }
}

/// The failure of a generation that the server ended without reporting `what`.
pub(super) fn ended_without(what: &str) -> GenerateError {
    GenerateError::InvalidResponse {
        message: format!("the server ended the generation without reporting its {what}"),
    }
}

fn invalid_tensor(error: InvalidTensor) -> GenerateError {
    GenerateError::InvalidResponse {
        message: error.to_string(),
    }
}

impl OutputResponse {
    /// What a generation's token deltas add up to.
    pub fn from_deltas(deltas: Vec<OutputTokenDelta>) -> Result<Self, InvalidTensor> {
        let delta_count = deltas.len();
        let mut tokens = Vec::with_capacity(delta_count);
        let mut logprobs = Vec::new();
        let mut topk_logprobs = Vec::with_capacity(delta_count);
        for delta in deltas {
            topk_logprobs.push(TopkOfDelta {
                rows: delta.topk_logprobs,
                row_count: delta.tokens.shape.first().copied().unwrap_or(0),
            });
            tokens.push(delta.tokens);
            logprobs.extend(delta.logprobs);
        }
        // A request asks for the logprobs of all of its tokens or of none of them.
        let every_delta_has_logprobs = logprobs.len() == delta_count;
        Ok(Self {
            tokens: concat_rows(&tokens)?.unwrap_or_else(no_tokens),
            logprobs: match every_delta_has_logprobs {
                true => concat_rows(&logprobs)?,
                false => None,
            },
            topk_logprobs: output_topk_logprobs(topk_logprobs)?,
        })
    }
}

/// The top-k tokens of one delta's output positions.
struct TopkOfDelta {
    /// `None` for a delta none of whose positions has any.
    rows: Option<TokenLogprobs>,
    /// How many output tokens the delta has.
    row_count: i64,
}

/// The top-k tokens of every output position, if any delta has some.
///
/// A delta is only as wide as the widest of its own rows, and has no top-k tokens at all
/// when none of its rows has any. Both are padded here, so that the result has a row for
/// every output token.
fn output_topk_logprobs(deltas: Vec<TopkOfDelta>) -> Result<Option<TokenLogprobs>, InvalidTensor> {
    if deltas.iter().all(|delta| delta.rows.is_none()) {
        return Ok(None);
    }
    let mut tokens = Vec::with_capacity(deltas.len());
    let mut logprobs = Vec::with_capacity(deltas.len());
    for delta in deltas {
        let rows = delta.rows.unwrap_or_else(|| empty_rows(delta.row_count));
        tokens.push(rows.tokens);
        logprobs.push(rows.logprobs);
    }
    let (Some(tokens), Some(logprobs)) = (concat_rows(&tokens)?, concat_rows(&logprobs)?) else {
        return Ok(None);
    };
    Ok(Some(TokenLogprobs { tokens, logprobs }))
}

/// `row_count` rows of top-k tokens that each have none.
fn empty_rows(row_count: i64) -> TokenLogprobs {
    let no_columns = |dtype| TensorData {
        dtype,
        shape: vec![row_count, 0],
        data: Bytes::new(),
        sparse_csr: None,
    };
    TokenLogprobs {
        tokens: no_columns(TensorDtype::Int32),
        logprobs: no_columns(TensorDtype::Float32),
    }
}

/// The output tokens of a generation that sampled none.
fn no_tokens() -> TensorData {
    TensorData {
        dtype: TensorDtype::Int32,
        shape: vec![0],
        data: Bytes::new(),
        sparse_csr: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate::event::{GenerationStarted, OutputEnded};
    use crate::generate::tensor::tests::{float32, int32};

    fn tokens(token_ids: &[i32], topk_logprobs: Option<TokenLogprobs>) -> GenerateEvent {
        GenerateEvent::OutputTokenDelta(OutputTokenDelta {
            tokens: int32(&[token_ids.len() as i64], token_ids),
            logprobs: None,
            topk_logprobs,
        })
    }

    /// The whole generation is its deltas added up, with a top-k row for every output
    /// token even though a delta is only as wide as its own rows and can have none.
    #[test]
    fn a_completed_generation_adds_up_its_deltas() {
        let two_wide = TokenLogprobs {
            tokens: int32(&[1, 2], &[10, 11]),
            logprobs: float32(&[1, 2], &[-1.0, -2.0]),
        };
        let mut events = vec![
            GenerateEvent::GenerationStarted(GenerationStarted {
                debug_id: "gen-1".to_owned(),
            }),
            tokens(&[1], Some(two_wide)),
            GenerateEvent::PromptUsage(PromptUsage { cached_tokens: 4 }),
            tokens(&[2], None),
        ];
        let unended = CompletedGeneration::from_events(events.clone());
        assert_eq!(unended.unwrap(), None);
        events.push(GenerateEvent::OutputEnded(OutputEnded {
            stop_reason: StopReason::Length,
        }));

        let completed = CompletedGeneration::from_events(events).unwrap().unwrap();
        assert_eq!(completed.stop_reason, StopReason::Length);
        assert_eq!(completed.usage.prompt, PromptUsage { cached_tokens: 4 });
        assert_eq!(completed.debug_id, "gen-1");
        assert_eq!(completed.output.tokens, int32(&[2], &[1, 2]));
        let topk_logprobs = completed.output.topk_logprobs.unwrap();
        assert_eq!(topk_logprobs.tokens, int32(&[2, 2], &[10, 11, 0, 0]));
        // NaN is not equal to itself, so the padded logprobs are compared as bytes.
        let expected = float32(&[2, 2], &[-1.0, -2.0, f32::NAN, f32::NAN]);
        assert_eq!(topk_logprobs.logprobs.data, expected.data);
    }

    /// A caller is promised the `debug_id` and the usage of every generation that
    /// completed. One that ended without either must fail, not complete with a gap.
    #[test]
    fn a_generation_that_ended_without_its_debug_id_or_usage_fails() {
        let started = GenerateEvent::GenerationStarted(GenerationStarted {
            debug_id: "gen-1".to_owned(),
        });
        let usage = GenerateEvent::PromptUsage(PromptUsage { cached_tokens: 4 });
        let ended = GenerateEvent::OutputEnded(OutputEnded {
            stop_reason: StopReason::Stop,
        });

        for events in [vec![usage, ended.clone()], vec![started, ended]] {
            let failure = CompletedGeneration::from_events(events).unwrap_err();
            assert!(
                matches!(failure, GenerateError::InvalidResponse { .. }),
                "{failure}"
            );
        }
    }
}
