//! An in-process API for the tests of generation: the token endpoint, the dynamic
//! client config, the inference stream and the telemetry endpoint, over real sockets.

use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::Router;
use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use prost::Message;
use tokio::sync::{mpsc, watch};

use super::tensor::tests::int32;
use crate::auth::test_jwt;
use crate::dynamic_client_config::REFETCH_DYNAMIC_CONFIG;
use crate::framing::{decode_frames, encode_frame};
use crate::proto;
use crate::proto::generate_response_payload::Variant as ResponseVariant;

/// What the API does once a stream has started a generation, a step at a time.
pub(crate) enum Step {
    /// Sends a response to the request that started the generation.
    Respond(Box<ResponseVariant>),
    /// Sends a response of a kind no version of the SDK knows, marked as one it must
    /// not skip.
    CriticalUnknown,
    /// Ends the response at once, without waiting for the client to drop the stream.
    CutOff,
    /// Waits for the client to end its request body.
    AwaitRequestBodyEnd,
}

/// The debug_id the API refuses a request with.
pub(crate) const REFUSAL_ID: &str = "refusal-1";

/// A refusal to open a stream.
pub(crate) struct Refusal {
    pub(crate) status: u16,
    /// The `WWW-Authenticate` header to answer with, if any.
    pub(crate) challenge: Option<&'static str>,
}

/// An answer to a request for a client's dynamic config.
pub(crate) struct DynamicConfigAnswer {
    pub(crate) status: u16,
    pub(crate) body: &'static str,
}

/// What the API has seen of its clients.
#[derive(Default, Clone)]
pub(crate) struct Seen {
    /// The `X-API-Key` header of each exchange of a key for a JWT.
    pub(crate) exchanged_keys: Vec<String>,
    /// The JWT each of those exchanges returned.
    pub(crate) minted_jwts: Vec<String>,
    /// The headers of each request for a client's dynamic config.
    pub(crate) dynamic_config_headers: Vec<HeaderMap>,
    /// The headers of each request to open a stream.
    pub(crate) stream_headers: Vec<HeaderMap>,
    pub(crate) starts: Vec<proto::GenerateRequest>,
    /// How many streams the client ended by dropping them: the response, or the
    /// request to open one that had no answer yet.
    pub(crate) dropped_streams: usize,
    /// Each batch of telemetry events a client reported.
    pub(crate) telemetry_batches: Vec<ReportedTelemetry>,
}

/// A request that reported a batch of telemetry events.
#[derive(Clone)]
pub(crate) struct ReportedTelemetry {
    pub(crate) headers: HeaderMap,
    pub(crate) body: serde_json::Value,
}

pub(crate) struct FakeApi {
    pub(crate) base_url: String,
    seen: watch::Sender<Seen>,
    /// The status every exchange of a key is refused with, if they are refused.
    exchange_refusal: Mutex<Option<StatusCode>>,
    /// Whether exchanges of a key go unanswered for now.
    holds_exchanges: watch::Sender<bool>,
    /// Whether a stream whose generation had its last response stays open for now.
    holds_stream_ends: watch::Sender<bool>,
    /// Each request for a client's dynamic config takes the first of these. Once none
    /// are left, the answer is that no flag is set.
    dynamic_config_answers: Mutex<VecDeque<DynamicConfigAnswer>>,
    /// Each request to open a stream takes the first of these, if any are left.
    refusals: Mutex<VecDeque<Refusal>>,
    /// What every stream does with its generation.
    script: fn() -> Vec<Step>,
    /// Sent with every answer to a request to open a stream.
    stream_answer_headers: Mutex<HeaderMap>,
    /// Whether requests for a client's dynamic config go unanswered.
    holds_dynamic_configs: AtomicBool,
    /// Whether requests to open a stream go unanswered.
    holds_stream_heads: AtomicBool,
    /// Whether the API closes the connection of a request to open a stream without
    /// answering it.
    drops_stream_requests: AtomicBool,
    /// Whether reports of telemetry events are refused as too large.
    refuses_telemetry: AtomicBool,
    /// How many of the next reports of telemetry events are refused with a status that
    /// can pass.
    telemetry_refusals_that_can_pass: AtomicUsize,
}

impl FakeApi {
    /// Serves an API whose streams follow `script`, after refusing to open one for each
    /// of `refusals`.
    pub(crate) async fn serve(refusals: Vec<Refusal>, script: fn() -> Vec<Step>) -> Arc<Self> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let api = Arc::new(Self {
            base_url: format!("http://{}", listener.local_addr().unwrap()),
            seen: watch::Sender::default(),
            exchange_refusal: Mutex::default(),
            holds_exchanges: watch::Sender::default(),
            holds_stream_ends: watch::Sender::default(),
            dynamic_config_answers: Mutex::default(),
            refusals: Mutex::new(refusals.into()),
            script,
            stream_answer_headers: Mutex::default(),
            holds_dynamic_configs: AtomicBool::new(false),
            holds_stream_heads: AtomicBool::new(false),
            drops_stream_requests: AtomicBool::new(false),
            refuses_telemetry: AtomicBool::new(false),
            telemetry_refusals_that_can_pass: AtomicUsize::new(0),
        });
        let app = Router::new()
            .route("/api/v1/auth/token", post(mint_jwt))
            .route(
                "/api/v1/inference/client/dynamic_config",
                post(dynamic_config),
            )
            .route("/api/v1/inference/generate", post(open_stream))
            .route("/api/v1/inference/telemetry", post(take_telemetry))
            .with_state(api.clone());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        api
    }

    /// From here on, the API refuses every exchange of a key for a JWT with `status`.
    pub(crate) fn refuse_exchanges_with(&self, status: u16) {
        let status = StatusCode::from_u16(status).unwrap();
        *self.exchange_refusal.lock().unwrap() = Some(status);
    }

    /// From here on, the API answers no exchange of a key until
    /// [`release_exchanges`](Self::release_exchanges).
    pub(crate) fn hold_exchanges(&self) {
        self.holds_exchanges.send_replace(true);
    }

    /// Answers the exchanges that were held, and those to come.
    pub(crate) fn release_exchanges(&self) {
        self.holds_exchanges.send_replace(false);
    }

    /// The next requests for a client's dynamic config get `answers`, one each.
    pub(crate) fn answer_dynamic_configs_with(&self, answers: Vec<DynamicConfigAnswer>) {
        self.dynamic_config_answers.lock().unwrap().extend(answers);
    }

    /// From here on, the API never answers a request for a client's dynamic config.
    pub(crate) fn hold_dynamic_configs(&self) {
        self.holds_dynamic_configs.store(true, Ordering::Relaxed);
    }

    /// From here on, the API sends `headers` with every answer to a request to open a
    /// stream.
    pub(crate) fn answer_streams_with(&self, headers: HeaderMap) {
        *self.stream_answer_headers.lock().unwrap() = headers;
    }

    /// From here on, the API never answers a request to open a stream: it reads the
    /// request, and leaves it unanswered until the client drops it.
    pub(crate) fn hold_stream_heads(&self) {
        self.holds_stream_heads.store(true, Ordering::Relaxed);
    }

    /// From here on, the API answers no request to open a stream: it reads the
    /// request's headers and closes its connection.
    pub(crate) fn drop_stream_requests(&self) {
        self.drops_stream_requests.store(true, Ordering::Relaxed);
    }

    /// From here on, the API refuses every report of telemetry events as it does a batch
    /// larger than it takes: with an error that is not retried, and the ask to fetch the
    /// dynamic config again.
    pub(crate) fn refuse_telemetry(&self) {
        self.refuses_telemetry.store(true, Ordering::Relaxed);
    }

    /// The API refuses the next `count` reports of telemetry events with a 503 that asks
    /// for a retry after 1 ms.
    pub(crate) fn refuse_telemetry_for_a_moment(&self, count: usize) {
        self.telemetry_refusals_that_can_pass
            .store(count, Ordering::Relaxed);
    }

    /// From here on, the API leaves a stream open once its generation has had its last
    /// response, until [`release_stream_ends`](Self::release_stream_ends).
    pub(crate) fn hold_stream_ends(&self) {
        self.holds_stream_ends.send_replace(true);
    }

    /// Ends the streams that were held, and those to come.
    pub(crate) fn release_stream_ends(&self) {
        self.holds_stream_ends.send_replace(false);
    }

    /// What the API has seen so far.
    pub(crate) fn seen(&self) -> Seen {
        self.seen.borrow().clone()
    }

    /// Waits until the API has seen what `expected` describes.
    pub(crate) async fn wait_to_see(&self, expected: impl FnMut(&Seen) -> bool) -> Seen {
        let mut seen = self.seen.subscribe();
        let seen = seen.wait_for(expected).await.unwrap();
        seen.clone()
    }
}

/// Responds that the generation started, as the server does first.
pub(crate) fn generation_started() -> Step {
    respond(ResponseVariant::GenerationStarted(
        proto::GenerationStarted {
            debug_id: "gen-1".to_owned(),
        },
    ))
}

/// Responds with how the prompt was billed, as the server does before it ends a
/// generation.
pub(crate) fn prompt_usage() -> Step {
    respond(ResponseVariant::PromptUsage(proto::PromptUsage {
        cached_tokens: 0,
    }))
}

/// Responds with the next `tokens` of the generation.
pub(crate) fn output_chunk(tokens: &[i32]) -> Step {
    respond(ResponseVariant::OutputChunk(proto::OutputChunk {
        output: Some(proto::TokenLogprobs {
            tokens: Some(int32(&[tokens.len() as i64], tokens).into()),
            logprobs: None,
        }),
        topk: None,
    }))
}

/// Responds that the generation ended.
pub(crate) fn output_ended(stop_reason: proto::StopReason) -> Step {
    respond(ResponseVariant::OutputEnded(proto::OutputEnded {
        stop_reason: stop_reason.into(),
    }))
}

/// Responds with `variant`.
pub(crate) fn respond(variant: ResponseVariant) -> Step {
    Step::Respond(Box::new(variant))
}

/// Mints an hour-long JWT for whatever key it is sent, unless the API refuses exchanges.
async fn mint_jwt(State(api): State<Arc<FakeApi>>, headers: HeaderMap) -> Response {
    if let Some(status) = *api.exchange_refusal.lock().unwrap() {
        return (status, "refused").into_response();
    }
    let key = headers["x-api-key"].to_str().unwrap().to_owned();
    api.seen.send_modify(|seen| seen.exchanged_keys.push(key));
    let mut held = api.holds_exchanges.subscribe();
    held.wait_for(|held| !held).await.unwrap();
    let issued = SystemTime::now();
    let jwt = test_jwt(issued, issued + Duration::from_secs(3600));
    let jwt = jwt.expose().to_owned();
    api.seen
        .send_modify(|seen| seen.minted_jwts.push(jwt.clone()));
    format!(r#"{{"jwt":"{jwt}"}}"#).into_response()
}

async fn dynamic_config(State(api): State<Arc<FakeApi>>, headers: HeaderMap) -> Response {
    api.seen
        .send_modify(|seen| seen.dynamic_config_headers.push(headers));
    if api.holds_dynamic_configs.load(Ordering::Relaxed) {
        return std::future::pending().await;
    }
    let answer = api.dynamic_config_answers.lock().unwrap().pop_front();
    let Some(answer) = answer else {
        return "{}".into_response();
    };
    let status = StatusCode::from_u16(answer.status).unwrap();
    (status, answer.body).into_response()
}

/// Takes a batch of telemetry events, as the server does: with 202.
async fn take_telemetry(
    State(api): State<Arc<FakeApi>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let body = serde_json::from_slice(&body).unwrap();
    let reported = ReportedTelemetry { headers, body };
    api.seen
        .send_modify(|seen| seen.telemetry_batches.push(reported));
    if api.refuses_telemetry.load(Ordering::Relaxed) {
        let refetch = [(REFETCH_DYNAMIC_CONFIG, "true")];
        return (StatusCode::UNPROCESSABLE_ENTITY, refetch).into_response();
    }
    let refusals = &api.telemetry_refusals_that_can_pass;
    let take_one = |count: usize| count.checked_sub(1);
    if refusals
        .try_update(Ordering::Relaxed, Ordering::Relaxed, take_one)
        .is_ok()
    {
        let retry_soon = [("retry-after-ms", "1")];
        return (StatusCode::SERVICE_UNAVAILABLE, retry_soon).into_response();
    }
    StatusCode::ACCEPTED.into_response()
}

async fn open_stream(State(api): State<Arc<FakeApi>>, headers: HeaderMap, body: Body) -> Response {
    api.seen
        .send_modify(|seen| seen.stream_headers.push(headers));
    if api.holds_stream_heads.load(Ordering::Relaxed) {
        return hold_head(&api, body).await;
    }
    if api.drops_stream_requests.load(Ordering::Relaxed) {
        // Unwinding out of the handler ends the task that serves the connection, which
        // closes it with no response. Unlike a panic, this prints nothing.
        std::panic::resume_unwind(Box::new("closing the connection"));
    }
    let mut response = answer_to_open_stream(&api, body);
    let answer_headers = api.stream_answer_headers.lock().unwrap().clone();
    response.headers_mut().extend(answer_headers);
    response
}

fn answer_to_open_stream(api: &Arc<FakeApi>, body: Body) -> Response {
    if let Some(refusal) = api.refusals.lock().unwrap().pop_front() {
        return refuse(refusal);
    }
    let (responses, response_body) = mpsc::channel::<Result<Bytes, Infallible>>(16);
    tokio::spawn(run_stream(api.clone(), body, responses));
    let response_body = futures_util::stream::unfold(response_body, |mut frames| async move {
        frames.recv().await.map(|frame| (frame, frames))
    });
    Response::new(Body::from_stream(response_body))
}

/// Reads a stream's requests without answering, until the client drops the stream.
async fn hold_head(api: &FakeApi, body: Body) -> Response {
    let _dropped = DroppedRequest { api };
    let mut requests = Box::pin(decode_frames(body.into_data_stream()));
    while next_request(&mut requests).await.is_some() {}
    std::future::pending().await
}

/// Records that the client dropped a request to open a stream that had no answer yet.
/// The server drops the handler of such a request, and this with it.
struct DroppedRequest<'a> {
    api: &'a FakeApi,
}

impl Drop for DroppedRequest<'_> {
    fn drop(&mut self) {
        self.api.seen.send_modify(|seen| seen.dropped_streams += 1);
    }
}

/// Refuses as the API does: with the debug_id that its logs know the refusal by.
fn refuse(refusal: Refusal) -> Response {
    let status = StatusCode::from_u16(refusal.status).unwrap();
    let body = format!(r#"{{"detail": "refused", "debug_id": "{REFUSAL_ID}"}}"#);
    let mut response = (status, body).into_response();
    if let Some(challenge) = refusal.challenge {
        let challenge = challenge.parse().unwrap();
        response.headers_mut().insert("www-authenticate", challenge);
    }
    response
}

/// Serves one stream: reads the request that starts its generation and follows the
/// script. If that gave the generation its last response, ends the response, as the
/// server does. Otherwise waits for the client to drop the stream. Whether or not the
/// client ended its request body, dropping the stream drops the response.
async fn run_stream(
    api: Arc<FakeApi>,
    body: Body,
    responses: mpsc::Sender<Result<Bytes, Infallible>>,
) {
    let mut requests = Box::pin(decode_frames(body.into_data_stream()).fuse());
    let Some(start) = next_request(&mut requests).await else {
        return;
    };
    let request_id = start.request_id;
    api.seen.send_modify(|seen| seen.starts.push(start));

    let mut had_last_response = false;
    for step in (api.script)() {
        let (variant, importance) = match step {
            Step::Respond(variant) => (Some(*variant), proto::Importance::Unspecified),
            // The SDK knows every variant, so a response of an unknown kind has none.
            Step::CriticalUnknown => (None, proto::Importance::Critical),
            Step::CutOff => return,
            Step::AwaitRequestBodyEnd => {
                let after_the_start = next_request(&mut requests).await;
                assert_eq!(after_the_start, None);
                continue;
            }
        };
        had_last_response = matches!(
            variant,
            Some(ResponseVariant::OutputEnded(_) | ResponseVariant::Error(_))
        );
        let response = proto::GenerateResponse {
            request_id: Some(request_id),
            payload: Some(proto::GenerateResponsePayload { variant }),
            importance: importance.into(),
        };
        let frame = encode_frame(&response.encode_to_vec()).unwrap();
        if responses.send(Ok(frame)).await.is_err() {
            return;
        }
    }
    let after_the_generation = next_request(&mut requests).await;
    assert_eq!(after_the_generation, None);
    if had_last_response {
        let mut held = api.holds_stream_ends.subscribe();
        tokio::select! {
            // Returning ends the response.
            _ = held.wait_for(|held| !held) => return,
            () = responses.closed() => {}
        }
    } else {
        responses.closed().await;
    }
    api.seen.send_modify(|seen| seen.dropped_streams += 1);
}

/// The stream's next request. `None` once the request body is over, whether the
/// client ended it or dropped the stream.
async fn next_request<S, E>(requests: &mut S) -> Option<proto::GenerateRequest>
where
    S: Stream<Item = Result<Bytes, E>> + Unpin,
{
    let frame = requests.next().await?.ok()?;
    Some(proto::GenerateRequest::decode(frame).unwrap())
}
