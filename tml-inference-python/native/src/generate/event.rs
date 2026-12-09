//! What a generation returns as it runs: [`GenerateEvent`].

use bytes::Bytes;
use prost::Message;

use super::error::GenerateError;
use super::tensor::TensorData;
use crate::proto;

/// One step of a generation, in the order the server sent it.
// Nearly every event of a generation is an `OutputTokenDelta`, so boxing the large variants
// would cost an allocation for each event and save almost nothing.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum GenerateEvent {
    GenerationStarted(GenerationStarted),
    PrefillResponse(PrefillResponse),
    PromptUsage(PromptUsage),
    OutputTokenDelta(OutputTokenDelta),
    /// Always the last event.
    OutputEnded(OutputEnded),
    Unrecognized(UnrecognizedEvent),
}

/// The server has started the generation. The first event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationStarted {
    /// What the server's logs know the generation by. For debugging only: quote it when
    /// reporting a problem and read nothing from it.
    pub debug_id: String,
}

/// What the request asked to know about the prompt. A field is `None` unless it was asked
/// for.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PrefillResponse {
    pub prompt_logprobs: Option<TensorData>,
    pub prompt_topk_logprobs: Option<TokenLogprobs>,
    pub target_token_logprobs: Option<TensorData>,
    pub prompt_alt_tokens: Option<TokenLogprobs>,
}

/// How the prompt was billed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptUsage {
    /// How many of the prompt's tokens were billed as read from the prefix cache.
    pub cached_tokens: i32,
}

/// The next tokens of a generation.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputTokenDelta {
    pub tokens: TensorData,
    /// `None` unless the request asked for logprobs.
    pub logprobs: Option<TensorData>,
    /// The most likely tokens at each of the positions, if the request asked for them.
    pub topk_logprobs: Option<TokenLogprobs>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutputEnded {
    pub stop_reason: StopReason,
}

/// Why a generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The model produced a stop token or a stop string.
    Stop,
    /// The generation reached its token limit or the end of the model's context.
    Length,
    /// The generation ended and the API does not know why.
    Unknown,
    /// A reason this version of the SDK does not know.
    Unrecognized,
}

/// A response this version of the SDK does not know.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnrecognizedEvent {
    /// The serialized response message.
    pub raw: Bytes,
}

/// Tokens and the logprob of each: two dense tensors of the same shape.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenLogprobs {
    pub tokens: TensorData,
    pub logprobs: TensorData,
}

impl GenerateEvent {
    /// Reads the response message in `frame` as an event of the generation that the
    /// request `request_id` started.
    ///
    /// Fails with the failure the server reported, if the response is one, and with
    /// [`GenerateError::InvalidResponse`] if the response cannot be read, belongs to
    /// another request, or is of a kind this SDK does not know and must not skip.
    pub fn decode(frame: Bytes, request_id: i32) -> Result<Self, GenerateError> {
        use proto::generate_response_payload::Variant;

        let response = proto::GenerateResponse::decode(frame.clone())
            .map_err(|error| invalid(format!("a response is not a message: {error}")))?;
        let Some(variant) = response.payload.and_then(|payload| payload.variant) else {
            return unrecognized(frame, response.importance);
        };
        // Before the request_id is checked: an error about the stream as a whole has none.
        if let Variant::Error(error) = variant {
            return Err(reported_failure(error, response.request_id));
        }
        if response.request_id != Some(request_id) {
            return Err(invalid(
                "a response is to a request this generation did not make".to_owned(),
            ));
        }
        match variant {
            Variant::GenerationStarted(started) => Ok(Self::GenerationStarted(GenerationStarted {
                debug_id: started.debug_id,
            })),
            Variant::PromptResponse(response) => Ok(Self::PrefillResponse(response.try_into()?)),
            Variant::PromptUsage(usage) => Ok(Self::PromptUsage(PromptUsage {
                cached_tokens: usage.cached_tokens,
            })),
            Variant::OutputChunk(chunk) => Ok(Self::OutputTokenDelta(chunk.try_into()?)),
            Variant::OutputEnded(ended) => Ok(Self::OutputEnded(OutputEnded {
                stop_reason: stop_reason(ended.stop_reason),
            })),
            Variant::Error(_) => unreachable!("returned above"),
        }
    }
}

/// The event for a response of a kind this SDK does not know, which arrived as `raw`.
/// Fails if the server gave it an `importance` that forbids skipping it.
fn unrecognized(raw: Bytes, importance: i32) -> Result<GenerateEvent, GenerateError> {
    match proto::Importance::try_from(importance) {
        Ok(proto::Importance::Critical) => Err(invalid(
            "the server sent a response that this version of the SDK does not know and \
             must not skip; a newer version of the SDK may be able to read it"
                .to_owned(),
        )),
        Ok(proto::Importance::Ignorable | proto::Importance::Unspecified) | Err(_) => {
            Ok(GenerateEvent::Unrecognized(UnrecognizedEvent { raw }))
        }
    }
}

/// The failure that `error` reports, in a response to the request `request_id`.
fn reported_failure(error: proto::GenerateError, request_id: Option<i32>) -> GenerateError {
    use proto::generate_error::Variant;

    match error.variant {
        Some(Variant::RequestError(proto::RequestError {
            status_code,
            message,
        })) => GenerateError::Failed {
            status_code,
            message,
            request_id,
            debug_id: None,
        },
        Some(Variant::StreamError(proto::StreamError {
            status_code,
            message,
            // The request that broke a rule of the stream, if one did. A stream has one
            // generation, which the error fails whichever request caused it.
            request_id: rule_breaker,
        })) => GenerateError::Failed {
            status_code,
            message,
            request_id: rule_breaker,
            debug_id: None,
        },
        // Whatever it is, it ended the generation.
        None => invalid("the generation failed with an error this SDK does not know".to_owned()),
    }
}

fn stop_reason(reason: i32) -> StopReason {
    match proto::StopReason::try_from(reason) {
        Ok(proto::StopReason::Stop) => StopReason::Stop,
        Ok(proto::StopReason::Length) => StopReason::Length,
        Ok(proto::StopReason::Unknown) => StopReason::Unknown,
        Ok(proto::StopReason::Unspecified) | Err(_) => StopReason::Unrecognized,
    }
}

impl TryFrom<proto::PromptResponse> for PrefillResponse {
    type Error = GenerateError;

    fn try_from(response: proto::PromptResponse) -> Result<Self, GenerateError> {
        Ok(Self {
            prompt_logprobs: response.prompt_logprobs.map(tensor).transpose()?,
            prompt_topk_logprobs: response
                .prompt_topk_logprobs
                .map(token_logprobs)
                .transpose()?,
            target_token_logprobs: response.target_token_logprobs.map(tensor).transpose()?,
            prompt_alt_tokens: response.prompt_alt_tokens.map(token_logprobs).transpose()?,
        })
    }
}

impl TryFrom<proto::OutputChunk> for OutputTokenDelta {
    type Error = GenerateError;

    fn try_from(chunk: proto::OutputChunk) -> Result<Self, GenerateError> {
        let output = chunk.output.unwrap_or_default();
        Ok(Self {
            tokens: required_tensor(output.tokens, "output tokens")?,
            logprobs: output.logprobs.map(tensor).transpose()?,
            topk_logprobs: chunk.topk.map(token_logprobs).transpose()?,
        })
    }
}

fn token_logprobs(pair: proto::TokenLogprobs) -> Result<TokenLogprobs, GenerateError> {
    Ok(TokenLogprobs {
        tokens: required_tensor(pair.tokens, "tokens")?,
        logprobs: required_tensor(pair.logprobs, "logprobs")?,
    })
}

fn required_tensor(
    data: Option<proto::TensorData>,
    what: &str,
) -> Result<TensorData, GenerateError> {
    match data {
        Some(data) => tensor(data),
        None => Err(invalid(format!("a response has no {what}"))),
    }
}

fn tensor(data: proto::TensorData) -> Result<TensorData, GenerateError> {
    TensorData::try_from(data).map_err(|error| invalid(error.to_string()))
}

fn invalid(message: String) -> GenerateError {
    GenerateError::InvalidResponse { message }
}

#[cfg(test)]
mod tests {
    use proto::generate_response_payload::Variant;

    use super::*;
    use crate::generate::tensor::tests::{float32, int32};

    const REQUEST_ID: i32 = 7;

    /// The frame of a response to `request_id` that carries `variant`.
    fn frame(request_id: Option<i32>, variant: Option<Variant>) -> Bytes {
        let response = proto::GenerateResponse {
            request_id,
            payload: Some(proto::GenerateResponsePayload { variant }),
            ..Default::default()
        };
        response.encode_to_vec().into()
    }

    /// The frame of a response to [`REQUEST_ID`] of a kind this SDK does not know, which
    /// the server gave `importance`.
    fn unknown_frame(importance: proto::Importance) -> Bytes {
        let response = proto::GenerateResponse {
            request_id: Some(REQUEST_ID),
            payload: Some(proto::GenerateResponsePayload { variant: None }),
            importance: importance.into(),
        };
        response.encode_to_vec().into()
    }

    /// The output tokens are what a generation is for: each field of a chunk must land
    /// in the event field of the same meaning.
    #[test]
    fn an_output_chunk_is_an_output_token_delta() {
        let chunk = proto::OutputChunk {
            output: Some(proto::TokenLogprobs {
                tokens: Some(int32(&[2], &[5, 6]).into()),
                logprobs: Some(float32(&[2], &[-0.5, -1.5]).into()),
            }),
            topk: None,
        };
        let event = GenerateEvent::decode(
            frame(Some(REQUEST_ID), Some(Variant::OutputChunk(chunk))),
            REQUEST_ID,
        );
        let expected = OutputTokenDelta {
            tokens: int32(&[2], &[5, 6]),
            logprobs: Some(float32(&[2], &[-0.5, -1.5])),
            topk_logprobs: None,
        };
        assert_eq!(event.unwrap(), GenerateEvent::OutputTokenDelta(expected));
    }

    /// An error about the stream as a whole names no request. It still ends the
    /// generation, so it must not be dropped as a response to some other request.
    #[test]
    fn an_error_without_a_request_id_fails_the_generation() {
        let error = proto::GenerateError {
            variant: Some(proto::generate_error::Variant::StreamError(
                proto::StreamError {
                    status_code: 422,
                    message: "out of order".to_owned(),
                    request_id: None,
                },
            )),
        };
        let failure = GenerateEvent::decode(frame(None, Some(Variant::Error(error))), REQUEST_ID);
        assert!(matches!(
            failure,
            Err(GenerateError::Failed { status_code: 422, message, request_id: None, .. }) if message == "out of order"
        ));
    }

    /// A newer server can send kinds of response this SDK does not know. One it marks as
    /// safe to skip must reach the caller as it is instead of failing the generation.
    #[test]
    fn an_ignorable_response_of_an_unknown_kind_is_kept_as_its_bytes() {
        let raw = unknown_frame(proto::Importance::Ignorable);
        let event = GenerateEvent::decode(raw.clone(), REQUEST_ID).unwrap();
        assert_eq!(
            event,
            GenerateEvent::Unrecognized(UnrecognizedEvent { raw })
        );
    }

    /// The server marks a response as critical when the others mean something else
    /// without it. Handing it on as one more unrecognized event would let a caller carry
    /// on with results it misreads, so it must fail the generation.
    #[test]
    fn a_critical_response_of_an_unknown_kind_fails_the_generation() {
        let raw = unknown_frame(proto::Importance::Critical);
        let failure = GenerateEvent::decode(raw, REQUEST_ID);
        assert!(matches!(
            failure,
            Err(GenerateError::InvalidResponse { .. })
        ));
    }
}
