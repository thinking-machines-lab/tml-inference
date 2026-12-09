//! A generation in progress: [`Generation`].

use std::fmt;
use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use bytes::Bytes;
use futures_util::Stream;
use reqwest::header::HeaderMap;
use tokio::sync::mpsc;

use super::aggregate::{ended_without, CompletedGeneration};
use super::client::{ClientShared, GenerateRequest};
use super::connection::{start_frame, GenerateStream};
use super::error::GenerateError;
use super::event::GenerateEvent;
use super::failure_event::failure_event;
use super::reading::{self, Received};
use crate::runtime::{runtime, RuntimeUnavailable};
use crate::telemetry::{EventName, RequestDetails, Severity, TelemetryEvent};

/// What one generation returns, from the moment it is started.
///
/// A task on the runtime runs the generation and passes on what the server returns, which
/// is kept until it is read. It is read once: [`events`](Self::events) and
/// [`completed`](Self::completed) each take the generation.
///
/// The generation runs for as long as it has a reader. When what read it is dropped
/// before the generation's last event, or the generation is dropped before anything
/// read it, its stream is dropped, which tells the server to stop.
pub struct Generation {
    /// What the task received and nothing has read yet.
    received: mpsc::UnboundedReceiver<Received>,
}

impl Generation {
    /// Starts `request` on the runtime and returns at once.
    pub(super) fn start(
        client: Arc<ClientShared>,
        request: GenerateRequest,
    ) -> Result<Self, RuntimeUnavailable> {
        let (sender, received) = mpsc::unbounded_channel();
        runtime()?.tokio().spawn(async move {
            let mut trace = Trace::start(&client);
            let ran = run(&client, request, &sender, &mut trace);
            if let Err(error) = ran.await {
                trace.failed(&error);
                // A reader that left is not told.
                let _ = sender.send(Err(error));
            }
        });
        Ok(Self { received })
    }

    /// The generation's events, in the order they arrive, to its last. If the
    /// generation fails, that is the last item. Dropping the stream before its last
    /// item stops the generation.
    pub fn events(self) -> impl Stream<Item = Received> + Send + 'static {
        reading::events(self.received)
    }

    /// Waits for the generation to end, and returns everything it returned. Fails for
    /// a generation that did not run to its end. Dropping the future before it is done
    /// stops the generation.
    pub fn completed(
        self,
    ) -> impl Future<Output = Result<CompletedGeneration, GenerateError>> + Send + 'static {
        reading::completed(self.received)
    }
}

/// Runs one generation on a stream of its own: opens the stream with the request that
/// starts the generation, and passes its events on through `sender` until its last.
/// The server then ends the stream, and this returns once it has, or once the client's
/// [deadline] for it has passed. If the generation's reader is gone before that last
/// event, which closes `sender`, the stream is dropped at once, as is a request to open
/// it that is still in flight.
///
/// [deadline]: crate::dynamic_client_config::DynamicClientConfig::stream_end_deadline_sec
async fn run(
    client: &ClientShared,
    request: GenerateRequest,
    sender: &mpsc::UnboundedSender<Received>,
    trace: &mut Trace<'_>,
) -> Result<(), GenerateError> {
    let start = start_frame(request.start)?;
    let opened = open_stream(client, &request.model_headers, &start, trace);
    let mut stream = tokio::select! {
        biased;
        () = sender.closed() => {
            trace.log(format_args!("its reader left before its stream was open"));
            trace.cancelled();
            return Ok(());
        }
        opened = opened => opened?,
    };
    trace.stream_opened();
    let mut has_usage = false;
    // Whether the generation has had its last event. Its stream is then left for the
    // server to end: dropping it would abort a request the server answered in full.
    let mut received_output_ended = false;
    // Until when the server has to end the stream. `None` before the generation's last
    // event, and for a client that sets no deadline.
    let mut stream_end_deadline = None;
    loop {
        tokio::select! {
            // A reader that left is acted on before a response that arrived with it
            // is read.
            biased;
            // Nothing can read what is still to come: all that is left is to drop the
            // stream. A reader that has the last event stops nothing by leaving.
            () = sender.closed(), if !received_output_ended => {
                trace.log(format_args!("its reader left: dropping its stream"));
                trace.cancelled();
                return Ok(());
            }
            event = stream.next_event() => {
                let event = match event {
                    Ok(event) => event,
                    // A stream that ends after its generation did is no failure.
                    Err(_) if received_output_ended => {
                        trace.log(format_args!("its stream ended"));
                        return Ok(());
                    }
                    // A failure does not say which generation failed: the response
                    // that started it did.
                    Err(error) => return Err(with_debug_id(error, &trace.debug_id)),
                };
                trace.event(&event);
                has_usage |= matches!(event, GenerateEvent::PromptUsage(_));
                if matches!(event, GenerateEvent::OutputEnded(_)) {
                    check_ended(&trace.debug_id, has_usage)?;
                    // Queued before the reader gets the last event, so that a reader
                    // that lets the process exit on it cannot outrun the report.
                    trace.completed();
                    received_output_ended = true;
                    stream_end_deadline = client
                        .dynamic_config_now()
                        .stream_end_deadline()
                        .and_then(|wait| tokio::time::Instant::now().checked_add(wait));
                }
                // A reader that left meanwhile is noticed above.
                let _ = sender.send(Ok(event));
            }
            // Read after the stream, so that an end that arrived in time is no drop.
            () = passed(stream_end_deadline) => {
                trace.log(format_args!(
                    "the server did not end its stream by the deadline: dropping it"
                ));
                return Ok(());
            }
        }
    }
}

/// Waits until `deadline`, or without end if there is none.
async fn passed(deadline: Option<tokio::time::Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline).await,
        None => std::future::pending().await,
    }
}

/// Fails for a generation that the server ended without its `debug_id` or its usage,
/// which it reports for every generation that runs to its end. The generation fails
/// here, and not only for what adds its events up, so that the failure is reported to
/// the API.
fn check_ended(debug_id: &Option<String>, has_usage: bool) -> Result<(), GenerateError> {
    if debug_id.is_none() {
        return Err(ended_without("debug_id"));
    }
    if !has_usage {
        return Err(ended_without("usage"));
    }
    Ok(())
}

/// `error` with `debug_id` in it, if it is a failure of the started generation.
fn with_debug_id(mut error: GenerateError, debug_id: &Option<String>) -> GenerateError {
    match &mut error {
        GenerateError::Failed {
            debug_id: known, ..
        }
        | GenerateError::Disconnected {
            debug_id: known, ..
        } => known.clone_from(debug_id),
        GenerateError::InvalidRequest { .. }
        | GenerateError::Auth(_)
        | GenerateError::NotStarted { .. }
        | GenerateError::Api(_)
        | GenerateError::Abandoned
        | GenerateError::InvalidResponse { .. } => {}
    }
    error
}

/// Opens the generation's stream as the client, with the headers that name the model.
async fn open_stream(
    client: &ClientShared,
    model_headers: &HeaderMap,
    start: &Bytes,
    trace: &Trace<'_>,
) -> Result<GenerateStream, GenerateError> {
    // The client's flags are for its generations, so each has them before it starts.
    client.dynamic_config().await;
    trace.log(format_args!("opening its stream"));
    client.open_stream(model_headers, start).await
}

/// The numbers of the process's generations, from 1.
static GENERATIONS: AtomicU64 = AtomicU64::new(1);

/// The params of the event that reports how a generation ended: seconds, as the client
/// saw them, from the start of the generation's task to that event, to its stream being
/// open, and to its first output tokens. The time to an open stream includes the waits
/// before the request is answered: for the client's first dynamic config, for its JWT,
/// and for a stream opened again after a refusal.
const DURATION_SECONDS: &str = "duration_seconds";
const STREAM_OPEN_SECONDS: &str = "stream_open_seconds";
const TIME_TO_FIRST_TOKEN_SECONDS: &str = "time_to_first_token_seconds";

/// What one generation logs for debugging, and the report of how it ended, timed from
/// its start. Each line names the generation by its number in the process and says how
/// long after its start it was logged, so that the lines of generations that run at once
/// can be told apart and timed.
struct Trace<'a> {
    client: &'a ClientShared,
    number: u64,
    started: Instant,
    /// What the server started the generation as. `None` until it says.
    debug_id: Option<String>,
    /// When the generation's stream opened. `None` until it does.
    stream_opened: Option<Instant>,
    /// When the generation's first output tokens arrived. `None` until they do.
    first_output: Option<Instant>,
}

impl<'a> Trace<'a> {
    fn start(client: &'a ClientShared) -> Self {
        Self {
            client,
            number: GENERATIONS.fetch_add(1, Ordering::Relaxed),
            started: Instant::now(),
            debug_id: None,
            stream_opened: None,
            first_output: None,
        }
    }

    /// Logs that the generation's stream is open, and notes when.
    fn stream_opened(&mut self) {
        self.stream_opened = Some(Instant::now());
        self.log(format_args!("its stream is open"));
    }

    /// Logs what `event` tells of how the generation is going.
    fn event(&mut self, event: &GenerateEvent) {
        match event {
            GenerateEvent::GenerationStarted(started) => {
                self.log(format_args!(
                    "the server started it as {}",
                    started.debug_id
                ));
                self.debug_id = Some(started.debug_id.clone());
            }
            GenerateEvent::OutputTokenDelta(_) if self.first_output.is_none() => {
                self.first_output = Some(Instant::now());
                self.log(format_args!("its first output tokens arrived"));
            }
            GenerateEvent::OutputEnded(ended) => {
                self.log(format_args!("ended: {:?}", ended.stop_reason));
            }
            GenerateEvent::PrefillResponse(_)
            | GenerateEvent::PromptUsage(_)
            | GenerateEvent::OutputTokenDelta(_)
            | GenerateEvent::Unrecognized(_) => {}
        }
    }

    /// Queues the report to the API that the generation ran to its end.
    fn completed(&self) {
        self.report_end(EventName::COMPLETED);
    }

    /// Queues the report to the API that the generation's reader left before its last
    /// event.
    fn cancelled(&self) {
        self.report_end(EventName::CANCELLED);
    }

    /// Queues the report to the API that the generation ended as `event_name` says,
    /// which is no failure.
    fn report_end(&self, event_name: EventName) {
        let request = RequestDetails {
            debug_id: self.debug_id.clone(),
            status_code: None,
        };
        let event = TelemetryEvent::new(event_name, Severity::Info, request);
        self.report(event);
    }

    /// Logs that the generation failed with `error`, and queues the report of the
    /// failure to the API.
    fn failed(&self, error: &GenerateError) {
        self.log(format_args!("failed: {error}"));
        if let Some(event) = failure_event(error, self.debug_id.as_deref()) {
            self.report(event);
        }
    }

    /// Queues `event`, which reports how the generation ended, with how long it took
    /// and, of what happened, how long after its start.
    fn report(&self, event: TelemetryEvent) {
        let seconds_since_start =
            |moment: Instant| moment.duration_since(self.started).as_secs_f64();
        let mut event = event.with_param(DURATION_SECONDS, seconds_since_start(Instant::now()));
        if let Some(stream_opened) = self.stream_opened {
            event = event.with_param(STREAM_OPEN_SECONDS, seconds_since_start(stream_opened));
        }
        if let Some(first_output) = self.first_output {
            event = event.with_param(
                TIME_TO_FIRST_TOKEN_SECONDS,
                seconds_since_start(first_output),
            );
        }
        self.client.report(event);
    }

    fn log(&self, what: fmt::Arguments<'_>) {
        let elapsed = self.started.elapsed().as_millis();
        let number = self.number;
        self.client
            .debug(format!("generation {number}, {elapsed} ms: {what}"));
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use futures_util::{FutureExt, StreamExt};
    use reqwest::header::{HeaderName, HeaderValue, RETRY_AFTER};

    use super::super::client::tests::{
        client_of, client_waiting_for_dynamic_config, config_of, shared_of,
    };
    use super::super::client::{ClientConfig, InferenceClient};
    use super::super::connection::ModelIdentifier;
    use super::super::event::StopReason;
    use super::super::tensor::tests::int32;
    use super::super::testing::{
        generation_started, output_chunk, output_ended, prompt_usage, respond, DynamicConfigAnswer,
        FakeApi, Refusal, Seen, Step, REFUSAL_ID,
    };
    use super::*;
    use crate::auth::{Credential, CredentialSource};
    use crate::http::{ApiError, StatusCode};
    use crate::proto;
    use crate::proto::generate_response_payload::Variant as ResponseVariant;

    fn start() -> proto::StartGenerate {
        let text = proto::EncodedTextChunk {
            tokens: Some(int32(&[3], &[1, 2, 3]).into()),
        };
        let chunks = vec![proto::PromptChunk {
            variant: Some(proto::prompt_chunk::Variant::EncodedText(text)),
        }];
        proto::StartGenerate {
            prompt: Some(proto::GeneratePrompt {
                variant: Some(proto::generate_prompt::Variant::Chunks(
                    proto::ChunksPrompt { chunks },
                )),
            }),
            generate_params: Some(proto::GenerateParams {
                max_tokens: Some(8),
                ..Default::default()
            }),
            prompt_options: None,
            output_options: None,
        }
    }

    fn request() -> GenerateRequest {
        let model = ModelIdentifier::WeightsPath {
            weights_path: "tinker://run/weights/final".to_owned(),
            base_model: "a-base-model".to_owned(),
        };
        GenerateRequest::new(&model, start()).unwrap()
    }

    /// The `X-API-Key` header of each request to open a stream that `api` has seen.
    fn credentials_sent(api: &FakeApi) -> Vec<String> {
        let seen = api.seen();
        let sent = seen.stream_headers.iter();
        sent.map(|headers| headers["x-api-key"].to_str().unwrap().to_owned())
            .collect()
    }

    /// The `count` telemetry events that `client` reports to `api` of the generations it
    /// ran. The client is dropped, so that it reports the last of them at once.
    async fn reported_events(
        client: InferenceClient,
        api: &FakeApi,
        count: usize,
    ) -> Vec<serde_json::Value> {
        drop(client);
        let events_of = |seen: &Seen| -> Vec<serde_json::Value> {
            let batches = seen.telemetry_batches.iter();
            let events = batches.flat_map(|batch| batch.body["events"].as_array().unwrap());
            events.cloned().collect()
        };
        let seen = api.wait_to_see(|seen| events_of(seen).len() == count).await;
        events_of(&seen)
    }

    /// Drives `running`, a generation run by hand, until `reader` has its last event.
    /// Panics if the generation returns first: its stream was to be held open.
    async fn read_to_last_event(
        mut running: impl Future<Output = Result<(), GenerateError>> + Unpin,
        reader: &mut mpsc::UnboundedReceiver<Received>,
    ) {
        loop {
            tokio::select! {
                biased;
                ran = &mut running => panic!("the stream was not held: {ran:?}"),
                received = reader.recv() => {
                    if matches!(received, Some(Ok(GenerateEvent::OutputEnded(_)))) {
                        return;
                    }
                }
            }
        }
    }

    /// The whole path of a generation: the client's key is exchanged for a JWT, the
    /// stream is opened for the model with that JWT and the request that starts the
    /// generation, and the responses reach the generation's one reader. The API is told
    /// that it ran to its end, or it cannot tell how many of a caller's generations
    /// succeed. It is also told how long the generation took to open its stream, to its
    /// first tokens and in all, which is how slow generations are seen from the caller's
    /// side.
    #[tokio::test]
    async fn a_generation_runs_to_its_end_on_a_stream_of_its_own() {
        let script = || {
            vec![
                generation_started(),
                output_chunk(&[7, 8]),
                output_chunk(&[9]),
                prompt_usage(),
                output_ended(proto::StopReason::Length),
            ]
        };
        let api = FakeApi::serve(Vec::new(), script).await;
        let client = client_of(&api);

        let generation = client.generate(request()).unwrap();
        let completed = generation.completed().await.unwrap();

        assert_eq!(completed.output.tokens, int32(&[3], &[7, 8, 9]));
        assert_eq!(completed.stop_reason, StopReason::Length);

        let seen = api.seen();
        let [headers] = &seen.stream_headers[..] else {
            panic!("{} streams were opened", seen.stream_headers.len());
        };
        assert_eq!(seen.exchanged_keys, ["tml-test-key"]);
        assert_eq!(headers["x-api-key"], seen.minted_jwts[0]);
        assert_eq!(headers["x-tinker-base-model"], "a-base-model");
        assert_eq!(
            headers["x-tinker-weights-path"],
            "tinker://run/weights/final"
        );
        let sent = proto::GenerateRequest {
            request_id: 1,
            payload: Some(proto::GenerateRequestPayload {
                variant: Some(proto::generate_request_payload::Variant::Input(start())),
            }),
        };
        assert_eq!(seen.starts, [sent]);
        let events = reported_events(client, &api, 1).await;
        let [event] = &events[..] else {
            panic!("{} events", events.len());
        };
        assert_eq!(event["event_name"], "generate.completed");
        assert_eq!(event["severity"], "INFO");
        assert_eq!(event["debug_id"], "gen-1");
        let seconds = |param: &str| event["params"][param].as_f64().unwrap();
        let stream_open = seconds("stream_open_seconds");
        let first_token = seconds("time_to_first_token_seconds");
        let duration = seconds("duration_seconds");
        assert!(
            stream_open <= first_token && first_token <= duration,
            "{stream_open} {first_token} {duration}"
        );
    }

    /// A refused request, such as one for a model the caller may not sample, must reach
    /// the reader with the server's status, not leave it waiting.
    #[tokio::test]
    async fn a_refusal_to_open_the_stream_fails_the_generation() {
        let forbidden = Refusal {
            status: 403,
            challenge: None,
        };
        let api = FakeApi::serve(vec![forbidden], Vec::new).await;

        let generation = client_of(&api).generate(request()).unwrap();

        let is_forbidden = |error: &GenerateError| {
            matches!(error, GenerateError::NotStarted { response, .. }
                if response.status == StatusCode::FORBIDDEN)
        };
        let error = generation.completed().await.unwrap_err();
        assert!(is_forbidden(&error), "{error}");
        // The 403 is about the caller, not the JWT, so another cannot help.
        assert_eq!(api.seen().stream_headers.len(), 1);
    }

    /// A server that is overloaded or restarting refuses a stream before it starts
    /// anything, so nothing is generated twice by asking again. A generation must not
    /// be lost to such a refusal.
    #[tokio::test]
    async fn a_stream_the_server_refuses_with_a_status_that_can_pass_is_opened_again() {
        let unavailable = Refusal {
            status: 503,
            challenge: None,
        };
        let script = || {
            vec![
                generation_started(),
                prompt_usage(),
                output_ended(proto::StopReason::Stop),
            ]
        };
        let api = FakeApi::serve(vec![unavailable], script).await;
        // Keeps the test from waiting out a backoff.
        api.answer_streams_with(HeaderMap::from_iter([(
            HeaderName::from_static("retry-after-ms"),
            HeaderValue::from_static("1"),
        )]));

        let generation = client_of(&api).generate(request()).unwrap();
        let completed = generation.completed().await.unwrap();

        assert_eq!(completed.stop_reason, StopReason::Stop);
        assert_eq!(api.seen().stream_headers.len(), 2);
    }

    /// The server may have started the generation of a request that got no answer.
    /// Asking again could generate, and bill, a second time, so a stream whose
    /// connection is lost before any answer must not be opened again.
    #[tokio::test]
    async fn a_stream_whose_request_gets_no_answer_is_not_opened_again() {
        let api = FakeApi::serve(Vec::new(), Vec::new).await;
        api.drop_stream_requests();

        let generation = client_of(&api).generate(request()).unwrap();

        let error = generation.completed().await.unwrap_err();
        assert!(
            matches!(error, GenerateError::Api(ApiError::Connection { .. })),
            "{error}"
        );
        assert_eq!(api.seen().stream_headers.len(), 1);
    }

    /// A server that is rate limiting a caller for minutes refuses every request sent
    /// sooner. The generation must fail with the wait the server asked for, so that the
    /// caller can wait it out, and not spend its retries inside that wait.
    #[tokio::test]
    async fn a_refusal_that_asks_for_a_long_wait_fails_the_generation_with_that_wait() {
        let rate_limited = Refusal {
            status: 429,
            challenge: None,
        };
        let api = FakeApi::serve(vec![rate_limited], Vec::new).await;
        api.answer_streams_with(HeaderMap::from_iter([(
            RETRY_AFTER,
            HeaderValue::from_static("120"),
        )]));

        let generation = client_of(&api).generate(request()).unwrap();

        let asks_to_wait = |error: &GenerateError| {
            matches!(error, GenerateError::NotStarted { response, .. }
                if response.status == StatusCode::TOO_MANY_REQUESTS
                    && response.headers[RETRY_AFTER] == "120")
        };
        let error = generation.completed().await.unwrap_err();
        assert!(asks_to_wait(&error), "{error}");
        assert_eq!(api.seen().stream_headers.len(), 1);
    }

    /// The report must tell a refusal the caller caused from one of the API: only the
    /// second is a failure of the API. It must say no more of the refusal than its
    /// status and its debug_id, which the API's own logs know it by.
    #[tokio::test]
    async fn a_refusal_to_open_the_stream_is_reported_as_an_api_status_error() {
        // The second generation's stream is refused once and asked for again three
        // times, each refused as well, before the generation fails.
        let statuses = [403, 503, 503, 503, 503];
        let refusals = statuses.map(|status| Refusal {
            status,
            challenge: None,
        });
        let api = FakeApi::serve(refusals.into(), Vec::new).await;
        // Keeps the test from waiting out a backoff.
        api.answer_streams_with(HeaderMap::from_iter([(
            HeaderName::from_static("retry-after-ms"),
            HeaderValue::from_static("1"),
        )]));
        let client = client_of(&api);

        for _ in 0..2 {
            let generation = client.generate(request()).unwrap();
            generation.completed().await.unwrap_err();
        }

        let events = reported_events(client, &api, 2).await;
        let reported: Vec<_> = events
            .iter()
            .map(|event| {
                (
                    event["event_name"].as_str().unwrap(),
                    event["severity"].as_str().unwrap(),
                    event["debug_id"].as_str().unwrap(),
                    event["status_code"].as_u64().unwrap(),
                )
            })
            .collect();
        let expected = [
            ("generate.api_status_error", "WARNING", REFUSAL_ID, 403),
            ("generate.api_status_error", "ERROR", REFUSAL_ID, 503),
        ];
        assert_eq!(reported, expected);
    }

    /// The server can revoke a JWT before its expiry. A generation must not be lost to
    /// that: the client must exchange its key for another JWT and open the stream with
    /// it.
    #[tokio::test]
    async fn a_jwt_the_server_rejects_is_replaced_and_the_stream_opened_with_the_new_one() {
        let invalid_token = Refusal {
            status: 401,
            challenge: Some(r#"Bearer error="invalid_token""#),
        };
        let script = || {
            vec![
                generation_started(),
                prompt_usage(),
                output_ended(proto::StopReason::Stop),
            ]
        };
        let api = FakeApi::serve(vec![invalid_token], script).await;

        let generation = client_of(&api).generate(request()).unwrap();
        let completed = generation.completed().await.unwrap();

        assert_eq!(completed.stop_reason, StopReason::Stop);
        let seen = api.seen();
        assert_eq!(seen.exchanged_keys.len(), 2);
        assert_eq!(credentials_sent(&api), seen.minted_jwts);
    }

    /// A JWT is replaced once. If the server rejects the replacement too, another would
    /// fare no better: the generation must fail with the rejection, not exchange and ask
    /// again without end.
    #[tokio::test]
    async fn a_second_rejection_of_the_jwt_fails_the_generation() {
        let invalid_token = || Refusal {
            status: 401,
            challenge: Some(r#"Bearer error="invalid_token""#),
        };
        let api = FakeApi::serve(vec![invalid_token(), invalid_token()], Vec::new).await;

        let generation = client_of(&api).generate(request()).unwrap();

        let is_unauthorized = |error: &GenerateError| {
            matches!(error, GenerateError::NotStarted { response, .. }
                if response.status == StatusCode::UNAUTHORIZED)
        };
        let error = generation.completed().await.unwrap_err();
        assert!(is_unauthorized(&error), "{error}");
        assert_eq!(api.seen().stream_headers.len(), 2);
    }

    /// The client's generations share the JWT that one of them exchanges the key for. A
    /// reader that leaves while that exchange is in flight must not undo it for the
    /// others, or each of them would run the credential's command and the exchange's
    /// retries again.
    #[tokio::test]
    async fn a_reader_that_leaves_during_the_exchange_does_not_stop_it_for_the_others() {
        let script = || {
            vec![
                generation_started(),
                prompt_usage(),
                output_ended(proto::StopReason::Stop),
            ]
        };
        let api = FakeApi::serve(Vec::new(), script).await;
        api.hold_exchanges();
        let client = client_of(&api);
        let left = client.generate(request()).unwrap();
        api.wait_to_see(|seen| seen.exchanged_keys.len() == 1).await;

        drop(left);
        let stayed = client.generate(request()).unwrap();
        api.release_exchanges();

        stayed.completed().await.unwrap();
        let seen = api.seen();
        assert_eq!(seen.exchanged_keys.len(), 1);
        assert_eq!(seen.stream_headers.len(), 1);
    }

    /// The client fetches its flags, and its generations only wait for them. A
    /// generation that fetched them itself would put a second request ahead of every
    /// stream.
    #[tokio::test]
    async fn a_clients_generations_wait_for_its_dynamic_config_without_fetching_it() {
        let script = || {
            vec![
                generation_started(),
                prompt_usage(),
                output_ended(proto::StopReason::Stop),
            ]
        };
        let api = FakeApi::serve(Vec::new(), script).await;
        let client = client_of(&api);

        for _ in 0..2 {
            let generation = client.generate(request()).unwrap();
            generation.completed().await.unwrap();
        }

        let seen = api.seen();
        assert_eq!(seen.dynamic_config_headers.len(), 1);
        assert_eq!(seen.stream_headers.len(), 2);
    }

    /// The flags only tune a client, so no generation may depend on them. A client that
    /// failed its caller whenever the config could not be fetched, or was sent in a form
    /// this version cannot read, would turn a bad flag into an outage of every caller.
    #[tokio::test]
    async fn a_generation_runs_when_the_dynamic_config_cannot_be_fetched_or_read() {
        let script = || {
            vec![
                generation_started(),
                prompt_usage(),
                output_ended(proto::StopReason::Stop),
            ]
        };
        let api = FakeApi::serve(Vec::new(), script).await;
        api.answer_dynamic_configs_with(vec![
            DynamicConfigAnswer {
                status: 503,
                body: r#"{"detail": "unavailable"}"#,
            },
            DynamicConfigAnswer {
                status: 200,
                body: r#"{"refresh_interval_sec": "soon"}"#,
            },
        ]);

        // A client's generations wait for its first fetch alone, so each answer is given
        // to a client of its own.
        for _ in 0..2 {
            let generation = client_of(&api).generate(request()).unwrap();
            let completed = generation.completed().await.unwrap();
            assert_eq!(completed.stop_reason, StopReason::Stop);
        }

        assert_eq!(api.seen().dynamic_config_headers.len(), 2);
    }

    /// A server that is slow to send the flags must not hold up what the client is for:
    /// past its bound, a generation runs on the defaults.
    #[tokio::test]
    async fn a_generation_stops_waiting_for_a_dynamic_config_that_is_slow_to_come() {
        let script = || {
            vec![
                generation_started(),
                prompt_usage(),
                output_ended(proto::StopReason::Stop),
            ]
        };
        let api = FakeApi::serve(Vec::new(), script).await;
        api.hold_dynamic_configs();
        let client = client_waiting_for_dynamic_config(&api, Duration::from_millis(10));

        let generation = client.generate(request()).unwrap();

        let completed = generation.completed().await.unwrap();
        assert_eq!(completed.stop_reason, StopReason::Stop);
    }

    /// A client that cannot get a JWT has no request to make. Its generation must fail
    /// with the reason, not wait forever.
    #[tokio::test]
    async fn a_generation_of_a_client_that_gets_no_jwt_fails_with_the_reason() {
        let api = FakeApi::serve(Vec::new(), Vec::new).await;
        let no_key = CredentialSource::ApiKey(Credential::from(String::new()));
        let client = InferenceClient::new(ClientConfig {
            credential_source: no_key,
            ..config_of(&api)
        })
        .unwrap();

        let generation = client.generate(request()).unwrap();

        let error = generation.completed().await.unwrap_err();
        assert!(matches!(error, GenerateError::Auth(_)), "{error}");
        assert!(api.seen().stream_headers.is_empty());
    }

    /// The server marks a response as critical when the others mean something else
    /// without it. The generation's reader may not carry on without it: it must fail,
    /// after the events that had arrived before it.
    #[tokio::test]
    async fn a_critical_response_of_an_unknown_kind_fails_the_generation() {
        let script = || vec![output_chunk(&[7]), Step::CriticalUnknown];
        let api = FakeApi::serve(Vec::new(), script).await;

        let generation = client_of(&api).generate(request()).unwrap();

        let events: Vec<_> = generation.events().collect().await;
        let [Ok(GenerateEvent::OutputTokenDelta(_)), Err(error)] = &events[..] else {
            panic!("{events:?}");
        };
        assert!(
            matches!(error, GenerateError::InvalidResponse { .. }),
            "{error}"
        );
    }

    /// A proxy on the way to the server may close a request whose body is left open
    /// with nothing in it, so a stream sends its start as its whole request body. Its
    /// generation must still be read after that, and its reader leaving must still
    /// stop the server and the billing: with the request complete, only dropping the
    /// response does.
    #[tokio::test]
    async fn a_generation_ends_its_request_body_and_is_still_read_and_still_stopped() {
        let script = || vec![Step::AwaitRequestBodyEnd, output_chunk(&[7])];
        let api = FakeApi::serve(Vec::new(), script).await;
        let generation = client_of(&api).generate(request()).unwrap();
        let mut events = Box::pin(generation.events());

        events.next().await.unwrap().unwrap();
        assert_eq!(api.seen().dropped_streams, 0);
        drop(events);

        api.wait_to_see(|seen| seen.dropped_streams == 1).await;
    }

    /// Decoding a failure cannot know the id the server gave the generation earlier on
    /// the stream. Without it, a caller reporting the failure has nothing that finds
    /// the generation in the server's logs.
    #[tokio::test]
    async fn a_failure_after_the_generation_started_carries_its_debug_id() {
        let script = || {
            vec![
                respond(ResponseVariant::GenerationStarted(
                    proto::GenerationStarted {
                        debug_id: "gen-1".to_owned(),
                    },
                )),
                respond(ResponseVariant::Error(proto::GenerateError {
                    variant: Some(proto::generate_error::Variant::RequestError(
                        proto::RequestError {
                            status_code: 503,
                            message: "overloaded".to_owned(),
                        },
                    )),
                })),
            ]
        };
        let api = FakeApi::serve(Vec::new(), script).await;
        let generation = client_of(&api).generate(request()).unwrap();

        let error = generation.completed().await.unwrap_err();
        assert!(
            matches!(&error, GenerateError::Failed { debug_id: Some(id), .. } if id == "gen-1"),
            "{error:?}"
        );
    }

    /// A response that ends before the generation does is a failure. Taking it for the
    /// end would hand the caller a truncated output as if it were whole. The failure
    /// names the generation and how far it got, or nobody can find it in the server's
    /// logs or tell a stalled stream from one that was cut.
    #[tokio::test]
    async fn a_response_cut_off_before_the_end_fails_the_generation() {
        let script = || vec![generation_started(), output_chunk(&[7]), Step::CutOff];
        let api = FakeApi::serve(Vec::new(), script).await;

        let generation = client_of(&api).generate(request()).unwrap();

        let events: Vec<_> = generation.events().collect().await;
        let [Ok(GenerateEvent::GenerationStarted(_)), Ok(GenerateEvent::OutputTokenDelta(_)), Err(error)] =
            &events[..]
        else {
            panic!("{} events", events.len());
        };
        assert!(
            matches!(
                error,
                GenerateError::Disconnected { debug_id: Some(id), events: 2, .. } if id == "gen-1"
            ),
            "{error:?}"
        );
        assert!(error.to_string().contains("after 2 events"), "{error}");
    }

    /// The server does not know which of its streams a client lost: it sees a client
    /// that left. The report must name the generation as the server started it, or the
    /// two sides of a dropped connection cannot be matched.
    #[tokio::test]
    async fn a_response_cut_off_before_the_end_is_reported_with_the_generations_debug_id() {
        let script = || vec![generation_started(), Step::CutOff];
        let api = FakeApi::serve(Vec::new(), script).await;
        let client = client_of(&api);

        let generation = client.generate(request()).unwrap();
        generation.completed().await.unwrap_err();

        let events = reported_events(client, &api, 1).await;
        let [event] = &events[..] else {
            panic!("{} events", events.len());
        };
        assert_eq!(event["event_name"], "generate.disconnected");
        assert_eq!(event["severity"], "ERROR");
        assert_eq!(event["debug_id"], "gen-1");
    }

    /// A server that ends a generation without what it reports for every one has broken
    /// the protocol, which it cannot see: to it, the generation ran to its end. The
    /// report is how the API is told, so the generation must fail where its failure is
    /// reported, whichever way it is read.
    #[tokio::test]
    async fn a_generation_ended_without_its_usage_fails_and_is_reported() {
        let script = || vec![generation_started(), output_ended(proto::StopReason::Stop)];
        let api = FakeApi::serve(Vec::new(), script).await;
        let client = client_of(&api);

        let generation = client.generate(request()).unwrap();

        let read: Vec<_> = generation.events().collect().await;
        let [Ok(GenerateEvent::GenerationStarted(_)), Err(error)] = &read[..] else {
            panic!("{read:?}");
        };
        assert!(
            matches!(error, GenerateError::InvalidResponse { .. }),
            "{error}"
        );
        let events = reported_events(client, &api, 1).await;
        let [event] = &events[..] else {
            panic!("{} events", events.len());
        };
        assert_eq!(event["event_name"], "generate.invalid_response");
        assert_eq!(event["debug_id"], "gen-1");
    }

    /// The server ends a stream once its generation has had its last response. A client
    /// that dropped the stream first would abort a request the server answered in full,
    /// which the proxies on the way to the server count as a client that left.
    /// So a generation must hold its stream until the server ends it, even once its
    /// reader has everything and is gone.
    #[tokio::test]
    async fn a_generation_that_ran_to_its_end_leaves_its_stream_for_the_server_to_end() {
        let script = || {
            vec![
                generation_started(),
                prompt_usage(),
                output_ended(proto::StopReason::Stop),
            ]
        };
        let api = FakeApi::serve(Vec::new(), script).await;
        api.hold_stream_ends();
        let client = client_of(&api);
        let client = shared_of(&client);
        let (sender, mut reader) = mpsc::unbounded_channel();
        let mut trace = Trace::start(client);
        let mut running = Box::pin(run(client, request(), &sender, &mut trace));

        read_to_last_event(&mut running, &mut reader).await;
        drop(reader);
        assert!((&mut running).now_or_never().is_none());

        api.release_stream_ends();
        running.await.unwrap();
        assert_eq!(api.seen().dropped_streams, 0);
    }

    /// A generation that has had its last event still holds its stream, and with it one
    /// of the client's connections, and its caller can no longer stop it. The deadline
    /// the server sets for its clients is what frees that connection when a stream is
    /// never ended: past it, the generation must drop the stream itself.
    #[tokio::test]
    async fn a_stream_the_server_does_not_end_is_dropped_at_the_clients_deadline() {
        let script = || {
            vec![
                generation_started(),
                prompt_usage(),
                output_ended(proto::StopReason::Stop),
            ]
        };
        let api = FakeApi::serve(Vec::new(), script).await;
        api.hold_stream_ends();
        api.answer_dynamic_configs_with(vec![DynamicConfigAnswer {
            status: 200,
            body: r#"{"stream_end_deadline_sec": 60}"#,
        }]);
        let client = client_of(&api);
        let client = shared_of(&client);
        let (sender, mut reader) = mpsc::unbounded_channel();
        let mut trace = Trace::start(client);
        let mut running = Box::pin(run(client, request(), &sender, &mut trace));

        read_to_last_event(&mut running, &mut reader).await;
        assert!((&mut running).now_or_never().is_none());

        tokio::time::pause();
        tokio::time::advance(Duration::from_secs(61)).await;
        let ran = (&mut running).now_or_never();
        tokio::time::resume();

        ran.expect("the stream is held past its deadline").unwrap();
        api.wait_to_see(|seen| seen.dropped_streams == 1).await;
    }

    /// Dropping what reads a generation is how a caller stops one it no longer wants:
    /// nothing can read the rest, so the stream must be dropped at once, which is what
    /// stops the server and the billing. The API sees a client that left, so the report
    /// must say the caller stopped the generation, and name it as the server started it,
    /// or a cancellation cannot be told from a lost connection.
    #[tokio::test]
    async fn a_generation_whose_reader_leaves_drops_its_stream() {
        let script = || vec![generation_started(), output_chunk(&[7])];
        let api = FakeApi::serve(Vec::new(), script).await;
        let client = client_of(&api);
        let generation = client.generate(request()).unwrap();
        let mut events = Box::pin(generation.events());
        // The reader leaves once output has started: after the first output tokens.
        events.next().await.unwrap().unwrap();
        events.next().await.unwrap().unwrap();

        drop(events);

        api.wait_to_see(|seen| seen.dropped_streams == 1).await;
        let events = reported_events(client, &api, 1).await;
        let [event] = &events[..] else {
            panic!("{} events", events.len());
        };
        assert_eq!(event["event_name"], "generate.cancelled");
        assert_eq!(event["severity"], "INFO");
        assert_eq!(event["debug_id"], "gen-1");
    }

    /// A caller whose reader leaves before its stream is opened must not be billed for
    /// a generation it never wanted: nothing may reach the route that samples.
    #[tokio::test]
    async fn a_generation_whose_reader_left_before_its_stream_is_opened_makes_no_request() {
        let api = FakeApi::serve(Vec::new(), Vec::new).await;
        let client = client_of(&api);
        let client = shared_of(&client);
        let (sender, reader) = mpsc::unbounded_channel();

        drop(reader);

        let ran = run(client, request(), &sender, &mut Trace::start(client)).await;
        assert!(ran.is_ok(), "{:?}", ran.err());
        assert!(api.seen().stream_headers.is_empty());
    }

    /// A server slow to answer may already be sampling. A caller whose reader leaves
    /// then must not wait out the client's 60 s timeout for the request to be dropped,
    /// nor be billed for what the server samples meanwhile.
    #[tokio::test]
    async fn a_generation_whose_reader_leaves_while_its_stream_opens_drops_the_request() {
        let api = FakeApi::serve(Vec::new(), Vec::new).await;
        api.hold_stream_heads();
        let generation = client_of(&api).generate(request()).unwrap();
        let reader = generation.completed();
        api.wait_to_see(|seen| seen.stream_headers.len() == 1).await;

        drop(reader);

        let dropped = api.wait_to_see(|seen| seen.dropped_streams == 1);
        let dropped = tokio::time::timeout(Duration::from_secs(10), dropped).await;
        assert!(dropped.is_ok(), "the request outlived its reader");
    }
}
