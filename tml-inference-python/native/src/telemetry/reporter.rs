//! The task that sends a client's telemetry events to the API: [`TelemetryReporter`].

use std::sync::Arc;
use std::time::Duration;

use reqwest::header::{HeaderMap, HeaderValue, CONTENT_TYPE};
use serde::Serialize;
use tokio_util::sync::CancellationToken;

use super::{TelemetryEvent, TelemetryQueue};
use crate::auth::AuthedRequestError;
use crate::dynamic_client_config::SharedDynamicClientConfig;
use crate::http::retry::ApiRequest;
use crate::http::{ApiError, HttpClient, Method, Request, Response};
use crate::logging::{LogLevel, Logger};

const TELEMETRY_PATH: &str = "/api/v1/inference/telemetry";

/// The longest a [drain](TelemetryReporter::drain) holds up a caller that is about to exit.
const DRAIN_TIMEOUT: Duration = Duration::from_secs(2);

/// The events of one request to the API.
#[derive(Serialize)]
struct TelemetryBatch<'a> {
    events: &'a [TelemetryEvent],
}

/// Sends the events a [`TelemetryQueue`] hands out to the API, through a client that
/// authenticates each report as the caller and retries one that fails by the rules of
/// the client's other whole-response requests: only a failure that can pass. Reporting
/// is best effort: an event that cannot be sent is dropped.
pub(crate) struct TelemetryReporter<C> {
    pub(crate) queue: Arc<TelemetryQueue>,
    /// Asked to fetch the client's flags again when an answer to a report says they are
    /// stale.
    dynamic_config: SharedDynamicClientConfig,
    http: C,
    logger: Arc<dyn Logger>,
}

impl<C> TelemetryReporter<C>
where
    C: HttpClient<Request = ApiRequest, Response = Response, Error = AuthedRequestError>,
{
    /// Reports the events of `queue` through `http`, which authenticates each report and
    /// retries one that fails in a way that can pass. An answer that says the flags of
    /// `dynamic_config` are stale asks for them to be fetched again.
    /// Makes no request until it [runs](Self::run).
    pub fn new(
        queue: Arc<TelemetryQueue>,
        dynamic_config: SharedDynamicClientConfig,
        http: C,
        logger: Arc<dyn Logger>,
    ) -> Self {
        Self {
            queue,
            dynamic_config,
            http,
            logger,
        }
    }

    /// Reports the events whenever a flush of them is due, until `client_gone`: the
    /// client and its generations are dropped. What they logged last is reported
    /// then, without waiting for its flush to be due, since a process often ends soon
    /// after its client does.
    pub async fn run(self: Arc<Self>, client_gone: CancellationToken) {
        loop {
            tokio::select! {
                () = self.queue.flush_due() => self.flush().await,
                () = client_gone.cancelled() => break,
            }
        }
        if self.queue.has_events() {
            self.flush().await;
        }
    }

    /// Reports the queued events, for at most [`DRAIN_TIMEOUT`], for a caller about to
    /// exit, which often is right after the failure its last events report. A report
    /// already in flight is not waited for: this and the flushes of [`run`](Self::run)
    /// may run at once, each with the events it took out of the queue.
    pub async fn drain(&self) {
        if tokio::time::timeout(DRAIN_TIMEOUT, self.flush())
            .await
            .is_err()
        {
            self.debug("gave up the wait for telemetry events to be reported".to_owned());
        }
    }

    /// Reports the queued events, a batch a request. A batch that still fails to send
    /// after its request's retries is dropped, and the events behind it wait for the
    /// next flush.
    async fn flush(&self) {
        loop {
            let events = self.queue.next_batch();
            if events.is_empty() {
                return;
            }
            let sent = self.send(&events).await;
            // Any answer to a report may say that the flags are stale, as the refusal of
            // a batch larger than the server takes does: the client batched it by a stale
            // flag.
            if let Some(headers) = answer_headers(&sent) {
                self.dynamic_config.refetch_if_asked(headers);
            }
            // The error is not logged: it can quote the answer of whatever was reached.
            if sent.is_err() {
                let dropped = events.len();
                self.debug(format!(
                    "dropped {dropped} telemetry events that failed to send"
                ));
                return;
            }
        }
    }

    async fn send(&self, events: &[TelemetryEvent]) -> Result<Response, AuthedRequestError> {
        let batch = TelemetryBatch { events };
        let body = serde_json::to_vec(&batch).expect("a batch of events is JSON");
        let request = Request::new(Method::POST, TELEMETRY_PATH)
            .expect("the telemetry path starts with `/`")
            .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .body(body);
        self.http.send(ApiRequest::from(request)).await
    }

    fn debug(&self, message: String) {
        self.logger.log(LogLevel::Debug, message);
    }
}

/// The headers of the API's answer to a report, if it answered.
fn answer_headers(sent: &Result<Response, AuthedRequestError>) -> Option<&HeaderMap> {
    let error = match sent {
        Ok(response) => return Some(&response.headers),
        Err(AuthedRequestError::Auth(_)) => return None,
        Err(AuthedRequestError::Request(error)) => error,
    };
    match error {
        ApiError::Status(response) | ApiError::ResponseValidation(response) => {
            Some(&response.headers)
        }
        ApiError::Connection { .. } | ApiError::Timeout { .. } => None,
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use reqwest::header::HeaderMap;
    use serde_json::json;

    use super::*;
    use crate::auth::{
        AuthedHttpClient, Credential, CredentialSource, CredentialTokenExchange, JwtAuthProvider,
    };
    use crate::generate::testing::FakeApi;
    use crate::http::retry::RetryingHttpClient;
    use crate::http::{
        ClientConnectionPoolType, ClientConnectionRegistry, HttpClientConfig, PooledHttpClient, Url,
    };
    use crate::logging::tests::discard;
    use crate::telemetry::test_event;
    use crate::time::SystemClock;

    /// What a reporter of the tests sends through: the pool of reports, authenticated
    /// with the JWT that the API mints for a key, and retried once.
    type ReportClient = RetryingHttpClient<
        AuthedHttpClient<PooledHttpClient, JwtAuthProvider<CredentialTokenExchange>>,
    >;

    /// A reporter to `api`, authenticated with a key that the API mints a JWT for, and
    /// the queue whose events it reports.
    fn reporter_of(api: &FakeApi) -> (TelemetryReporter<ReportClient>, Arc<TelemetryQueue>) {
        let base_url = Url::parse(&api.base_url).unwrap();
        let pooled = |pool_type| {
            ClientConnectionRegistry::global().get(HttpClientConfig {
                base_url: base_url.clone(),
                pool_type,
                headers: HeaderMap::new(),
                timeout: Duration::from_secs(5),
            })
        };
        let source = CredentialSource::ApiKey(Credential::from("tml-test-key".to_owned()));
        let exchange = CredentialTokenExchange::for_credential_source(
            pooled(ClientConnectionPoolType::Auth),
            source,
        );
        let auth = JwtAuthProvider::new(exchange, SystemClock, discard());
        let authed = AuthedHttpClient::new(pooled(ClientConnectionPoolType::Telemetry), auth);
        let http = RetryingHttpClient::new(authed, 1, SystemClock);
        let dynamic_config = SharedDynamicClientConfig::default();
        let queue = Arc::new(TelemetryQueue::new(discard(), true, dynamic_config.clone()));
        let reporter = TelemetryReporter::new(queue.clone(), dynamic_config, http, discard());
        (reporter, queue)
    }

    /// This is the whole path an event takes to the API. The server authenticates the
    /// batch and reads these fields, so one sent without the caller's credential, or in
    /// another shape, is refused and the events are lost.
    #[tokio::test]
    async fn queued_events_are_reported_in_one_batch_as_the_caller() {
        let api = FakeApi::serve(Vec::new(), Vec::new).await;
        let (reporter, queue) = reporter_of(&api);
        queue.push(test_event());
        queue.push(test_event());

        reporter.flush().await;

        let seen = api.seen();
        let [batch] = &seen.telemetry_batches[..] else {
            panic!("{} batches were reported", seen.telemetry_batches.len());
        };
        assert_eq!(batch.headers["x-api-key"], seen.minted_jwts[0]);
        let fields: Vec<_> = batch.body.as_object().unwrap().keys().collect();
        assert_eq!(fields, ["events"]);
        let events = batch.body["events"].as_array().unwrap();
        let reported: Vec<_> = events
            .iter()
            .map(|event| (&event["event_name"], &event["severity"], &event["debug_id"]))
            .collect();
        let name = json!("test.event");
        let severity = json!("ERROR");
        let debug_id = json!("gen-1");
        let expected = (&name, &severity, &debug_id);
        assert_eq!(reported, [expected, expected]);
        assert!(events.iter().all(|event| event["timestamp"].is_f64()));
    }

    /// An API that is briefly overloaded refuses a report with a status that can pass.
    /// The report must be sent again, as the client's other requests are, or the events
    /// of a client that reports during such a moment are lost.
    #[tokio::test]
    async fn a_report_refused_with_a_status_that_can_pass_is_sent_again() {
        let api = FakeApi::serve(Vec::new(), Vec::new).await;
        api.refuse_telemetry_for_a_moment(1);
        let (reporter, queue) = reporter_of(&api);
        queue.push(test_event());

        reporter.flush().await;

        let seen = api.seen();
        let [refused, taken] = &seen.telemetry_batches[..] else {
            panic!("{} batches were reported", seen.telemetry_batches.len());
        };
        assert_eq!(refused.body, taken.body);
        assert_eq!(taken.body["events"].as_array().unwrap().len(), 1);
    }

    /// Clients report most when the API is failing. One that kept a batch the API
    /// refused, and sent it again at every flush, would add to the load of an API that
    /// is already struggling.
    #[tokio::test]
    async fn a_batch_that_fails_to_send_is_dropped() {
        let api = FakeApi::serve(Vec::new(), Vec::new).await;
        api.refuse_telemetry();
        let (reporter, queue) = reporter_of(&api);
        queue.push(test_event());

        reporter.flush().await;
        reporter.flush().await;

        assert_eq!(api.seen().telemetry_batches.len(), 1);
    }

    /// The server authenticates a report as it does any request, so events sent
    /// without the client's JWT are lost. So are the last events of a client that is
    /// dropped while they wait for the next flush, and those say what a process ended
    /// on.
    #[tokio::test]
    async fn telemetry_events_are_reported_with_the_clients_jwt_to_the_last() {
        let api = FakeApi::serve(Vec::new(), Vec::new).await;
        let (reporter, queue) = reporter_of(&api);
        let client_gone = CancellationToken::new();
        let reporting = tokio::spawn(Arc::new(reporter).run(client_gone.clone()));

        // The event waits out the flush interval, so only the report made once the
        // client is gone can send it.
        queue.push(test_event());
        client_gone.cancel();
        reporting.await.unwrap();

        let seen = api.seen();
        let [batch] = &seen.telemetry_batches[..] else {
            panic!("{} batches were reported", seen.telemetry_batches.len());
        };
        assert_eq!(batch.headers["x-api-key"], seen.minted_jwts[0]);
    }
}
