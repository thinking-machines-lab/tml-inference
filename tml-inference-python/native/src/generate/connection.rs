//! The inference stream as its messages: [`GenerateStream`].

use std::pin::Pin;
use std::time::Instant;

use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use prost::Message;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue, InvalidHeaderValue};

use super::error::{GenerateError, StreamEnding};
use super::event::GenerateEvent;
use crate::framing::{decode_frames, encode_frame, DecodeError};
use crate::http::{ApiError, DuplexExchange, HttpClient, Method, Request, RequestBodySender};
use crate::proto;

const GENERATE_PATH: &str = "/api/v1/inference/generate";
const BASE_MODEL_HEADER: HeaderName = HeaderName::from_static("x-tinker-base-model");
const WEIGHTS_PATH_HEADER: HeaderName = HeaderName::from_static("x-tinker-weights-path");

/// The model every generation of a stream samples.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelIdentifier {
    /// A base model, sampled as it is.
    BaseModel { model_name: String },
    /// Weights at a `tinker://` path, sampled on their base model.
    WeightsPath {
        weights_path: String,
        base_model: String,
    },
}

impl ModelIdentifier {
    /// The request headers that name the model. Fails if a name cannot be sent as a
    /// header value.
    pub fn headers(&self) -> Result<HeaderMap, InvalidHeaderValue> {
        let mut headers = HeaderMap::new();
        match self {
            Self::BaseModel { model_name } => {
                headers.insert(BASE_MODEL_HEADER, HeaderValue::from_str(model_name)?);
            }
            Self::WeightsPath {
                weights_path,
                base_model,
            } => {
                headers.insert(BASE_MODEL_HEADER, HeaderValue::from_str(base_model)?);
                headers.insert(WEIGHTS_PATH_HEADER, HeaderValue::from_str(weights_path)?);
            }
        }
        Ok(headers)
    }
}

/// The request_id of the request that starts a stream's generation: the stream's first.
pub const START_REQUEST_ID: i32 = 1;

/// The frame of the request that starts a stream's generation.
pub fn start_frame(start: proto::StartGenerate) -> Result<Bytes, GenerateError> {
    use proto::generate_request_payload::Variant;

    request_frame(START_REQUEST_ID, Variant::Input(start))
}

/// The frame of a request that carries `variant` under `request_id`. Fails for a
/// request longer than a frame can carry.
fn request_frame(
    request_id: i32,
    variant: proto::generate_request_payload::Variant,
) -> Result<Bytes, GenerateError> {
    let request = proto::GenerateRequest {
        request_id,
        payload: Some(proto::GenerateRequestPayload {
            variant: Some(variant),
        }),
    };
    encode_frame(&request.encode_to_vec()).map_err(|error| GenerateError::InvalidRequest {
        message: format!("the request cannot be sent: {error}"),
    })
}

/// One open inference stream and its generation: the frames of the server's responses
/// come back as they arrive.
///
/// Dropping the stream ends it: the connection drops the exchange, which is how the
/// client tells the server that it is done.
pub struct GenerateStream {
    /// Held so that an open request body stays open: dropping it aborts the request.
    /// `None` for a request sent with its whole body.
    _requests: Option<RequestBodySender>,
    response_headers: HeaderMap,
    responses: Pin<Box<dyn Stream<Item = Result<Bytes, DecodeError<ApiError>>> + Send>>,
    opened_at: Instant,
    events: u64,
    /// When the last event arrived, or the stream opened if none has.
    last_event_at: Instant,
}

impl GenerateStream {
    /// Opens a stream through `http`, which authenticates the request as the caller,
    /// with the request `headers`, which name the model to sample, and starts its
    /// generation: `start`, a [`start_frame`], is the whole request body. A stream has
    /// nothing to send after it, and a proxy on the way to the server may close a
    /// request whose body is left open with nothing in it. Fails with the server's
    /// status if it refuses the caller or the model.
    pub(crate) async fn open<C>(
        http: &C,
        headers: &HeaderMap,
        start: Bytes,
    ) -> Result<Self, GenerateError>
    where
        C: HttpClient<Response = DuplexExchange>,
        C::Request: From<Request>,
        GenerateError: From<C::Error>,
    {
        let request = Request::new(Method::POST, GENERATE_PATH)
            .expect("the generate path starts with `/`")
            .body(start);
        let request = headers.iter().fold(request, |request, (name, value)| {
            request.header(name.clone(), value.clone())
        });
        let exchange = http.send(request.into()).await?;
        let opened_at = Instant::now();
        Ok(Self {
            _requests: exchange.request_body,
            response_headers: exchange.response_headers,
            responses: Box::pin(decode_frames(exchange.response_body)),
            opened_at,
            events: 0,
            last_event_at: opened_at,
        })
    }

    /// The headers the server opened the stream's response with.
    pub fn response_headers(&self) -> &HeaderMap {
        &self.response_headers
    }

    /// The next event of the stream's generation. Fails if the server ends the stream
    /// instead: a generation ends with an event, not with its stream. The failure does
    /// not know the generation's debug_id.
    pub async fn next_event(&mut self) -> Result<GenerateEvent, GenerateError> {
        let Some(frame) = self.responses.next().await else {
            return Err(self.disconnected(StreamEnding::Ended));
        };
        let frame = frame.map_err(|error| match error {
            DecodeError::Source(error) => self.disconnected(StreamEnding::ReadFailed {
                message: error.to_string(),
            }),
            // A response that ended inside a frame is a connection lost on the way.
            DecodeError::Framing(_) => self.disconnected(StreamEnding::EndedInsideFrame),
        })?;
        let event = GenerateEvent::decode(frame, START_REQUEST_ID)?;
        self.events += 1;
        self.last_event_at = Instant::now();
        Ok(event)
    }

    /// The failure of a stream that ended, as `ending` says, before its generation did.
    fn disconnected(&self, ending: StreamEnding) -> GenerateError {
        let now = Instant::now();
        GenerateError::Disconnected {
            debug_id: None,
            open_for: now - self.opened_at,
            events: self.events,
            idle_for: now - self.last_event_at,
            ending,
        }
    }
}
