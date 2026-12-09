//! Where generations start: [`InferenceClient`].

use std::future::Future;
use std::sync::{Arc, Weak};
use std::time::Duration;

use bytes::Bytes;
use reqwest::header::{HeaderMap, InvalidHeaderValue};
use tokio_util::sync::{CancellationToken, DropGuard};

use super::connection::{GenerateStream, ModelIdentifier};
use super::deprecation;
use super::error::GenerateError;
use super::generation::Generation;
use crate::auth::{
    AuthError, AuthedHttpClient, Authenticator, Credential, CredentialSource,
    CredentialTokenExchange, JwtAuthProvider,
};
use crate::dynamic_client_config::{DynamicClientConfig, SharedDynamicClientConfig};
use crate::http::retry::{RetryingHttpClient, DEFAULT_MAX_RETRIES};
use crate::http::{
    ClientConnectionPoolType, ClientConnectionRegistry, DuplexHttpClient, HttpClientConfig,
    PooledHttpClient, Url,
};
use crate::logging::{LogLevel, Logger};
use crate::proto;
use crate::runtime::{runtime, RuntimeUnavailable};
use crate::telemetry::{TelemetryEvent, TelemetryQueue, TelemetryReporter};
use crate::time::SystemClock;

/// Bounds the wait for the server to open a stream. A generation itself has no deadline.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);
/// Bounds each attempt to exchange the credential for a JWT.
const EXCHANGE_TIMEOUT: Duration = Duration::from_secs(60);
/// Bounds each attempt to report a batch of telemetry events.
const TELEMETRY_TIMEOUT: Duration = Duration::from_secs(5);
/// Bounds a generation's wait for the client's first dynamic config. The fetch of the
/// config is not cut short with it.
const DYNAMIC_CONFIG_WAIT: Duration = Duration::from_secs(15);
/// How many more times a generation asks for its stream after the server refused to
/// open it with a status that can pass.
const MAX_OPEN_RETRIES: u32 = 3;
/// How many more times a report of telemetry events is sent after a failure that can pass.
/// Fewer than other requests: reporting is best effort, and a report being retried holds up
/// the events behind it.
const MAX_TELEMETRY_RETRIES: u32 = 3;

/// What an [`InferenceClient`] is made from.
pub struct ClientConfig {
    /// The API origin plus any path prefix.
    pub base_url: Url,
    /// Sent with every request, such as the SDK's user agent.
    pub headers: HeaderMap,
    /// Where the credential that the client authenticates with comes from.
    pub credential_source: CredentialSource,
    /// Where the client logs what no caller is told, such as how each generation went.
    pub logger: Arc<dyn Logger>,
    /// Whether the client reports telemetry events to the API.
    pub telemetry_enabled: bool,
}

/// Starts generations against one API.
///
/// The client holds no state about its generations. It keeps the JWT that
/// authenticates their requests, which the server mints in exchange for the credential
/// from the client's source. A task on the runtime reports the client's telemetry
/// events to the API with that JWT.
#[derive(Clone)]
pub struct InferenceClient {
    shared: Arc<ClientShared>,
}

/// What a client's clones and its generations share.
pub(super) struct ClientShared {
    api: ApiClient,
    streams: StreamClient,
    logger: Arc<dyn Logger>,
    /// The flags the server sets for the client, as their last fetch left them.
    dynamic_config: SharedDynamicClientConfig,
    /// How long a generation waits for the first fetch of `dynamic_config` to end.
    dynamic_config_wait: Duration,
    /// Where the client's telemetry events wait to be reported.
    telemetry: Arc<TelemetryQueue>,
    /// Reports the client's telemetry events to the API. `None` when telemetry is off.
    reporter: Option<Arc<TelemetryReporter<ApiClient>>>,
    /// Tells the task that reports the client's telemetry once the client and its
    /// generations are gone.
    _gone: DropGuard,
}

/// Sends the client's requests whose response is read whole, with the client's JWT.
type ApiClient = RetryingHttpClient<AuthedHttpClient<PooledHttpClient, ClientAuth>>;

/// Opens the streams of the client's generations, with the client's JWT. The server
/// may have started the generation of a request that it did not answer, so only a
/// request that it refused is sent again.
type StreamClient = RetryingHttpClient<AuthedHttpClient<DuplexHttpClient, ClientAuth>>;

/// Authenticates a client's requests with the JWT that the client keeps.
///
/// What gets the JWT, or replaces it, runs to its end on a task of its own. The
/// client's generations share the JWT, so a generation that stops waiting, as one
/// whose reader left does, must not stop the exchange for the others.
#[derive(Clone)]
struct ClientAuth {
    provider: JwtAuthProvider<CredentialTokenExchange>,
}

impl Authenticator for ClientAuth {
    async fn token(&self) -> Result<Credential, AuthError> {
        let provider = self.provider.clone();
        on_its_own_task(async move { provider.token().await }).await
    }

    async fn replace(&self, rejected: &Credential) -> Result<Option<Credential>, AuthError> {
        let provider = self.provider.clone();
        let rejected = rejected.clone();
        let replaced = async move { provider.replace(&rejected).await };
        Ok(Some(on_its_own_task(replaced).await?))
    }
}

/// Waits for `exchange`, which runs to its end on a task of its own.
async fn on_its_own_task<F>(exchange: F) -> Result<Credential, AuthError>
where
    F: Future<Output = Result<Credential, AuthError>> + Send + 'static,
{
    match tokio::spawn(exchange).await {
        Ok(exchanged) => exchanged,
        Err(stopped) => match stopped.try_into_panic() {
            Ok(panic) => std::panic::resume_unwind(panic),
            // Nothing aborts the task, so the runtime is shutting down, and it drops
            // what waits here too.
            Err(_) => std::future::pending().await,
        },
    }
}

/// A generation to start: the model, and what to sample from it.
#[derive(Debug, PartialEq)]
pub struct GenerateRequest {
    pub(super) model_headers: HeaderMap,
    pub(super) start: proto::StartGenerate,
}

impl GenerateRequest {
    /// Fails if the model's name cannot be sent as a header value.
    pub fn new(
        model: &ModelIdentifier,
        start: proto::StartGenerate,
    ) -> Result<Self, InvalidHeaderValue> {
        Ok(Self {
            model_headers: model.headers()?,
            start,
        })
    }
}

impl InferenceClient {
    /// Starts to fetch the client's dynamic config in the background, where it is kept
    /// current for as long as the client is in use, and returns at once.
    pub fn new(config: ClientConfig) -> Result<Self, RuntimeUnavailable> {
        Self::waiting_for_dynamic_config(config, DYNAMIC_CONFIG_WAIT)
    }

    /// [`new`](Self::new), for a client whose generations wait `dynamic_config_wait` for
    /// its first dynamic config.
    fn waiting_for_dynamic_config(
        config: ClientConfig,
        dynamic_config_wait: Duration,
    ) -> Result<Self, RuntimeUnavailable> {
        // Not the whole URL: one can carry a password.
        let origin = config.base_url.origin().ascii_serialization();
        let made = format!("inference client of {origin}{}", config.base_url.path());
        config.logger.log(LogLevel::Debug, made);
        let registry = ClientConnectionRegistry::global();
        let exchange_http = registry.get(HttpClientConfig {
            base_url: config.base_url.clone(),
            pool_type: ClientConnectionPoolType::Auth,
            headers: config.headers.clone(),
            timeout: EXCHANGE_TIMEOUT,
        });
        let exchange =
            CredentialTokenExchange::for_credential_source(exchange_http, config.credential_source);
        let auth = ClientAuth {
            provider: JwtAuthProvider::new(exchange, SystemClock, config.logger.clone()),
        };
        // The queue reads its limits from the config that the client's fetches replace.
        let dynamic_config = SharedDynamicClientConfig::default();
        let telemetry = Arc::new(TelemetryQueue::new(
            config.logger.clone(),
            config.telemetry_enabled,
            dynamic_config.clone(),
        ));
        let gone = CancellationToken::new();
        let mut reporter = None;
        if config.telemetry_enabled {
            let telemetry_http = registry.get(HttpClientConfig {
                base_url: config.base_url.clone(),
                pool_type: ClientConnectionPoolType::Telemetry,
                headers: config.headers.clone(),
                timeout: TELEMETRY_TIMEOUT,
            });
            let reporting = Arc::new(TelemetryReporter::new(
                telemetry.clone(),
                dynamic_config.clone(),
                RetryingHttpClient::new(
                    AuthedHttpClient::new(telemetry_http, auth.clone()),
                    MAX_TELEMETRY_RETRIES,
                    SystemClock,
                ),
                config.logger.clone(),
            ));
            runtime()?
                .tokio()
                .spawn(reporting.clone().run(gone.clone()));
            reporter = Some(reporting);
        }
        let request_http = || {
            registry.get(HttpClientConfig {
                base_url: config.base_url.clone(),
                pool_type: ClientConnectionPoolType::Stream,
                headers: config.headers.clone(),
                timeout: REQUEST_TIMEOUT,
            })
        };
        let api = AuthedHttpClient::new(request_http(), auth.clone());
        let streams = AuthedHttpClient::new(DuplexHttpClient::new(request_http()), auth);
        let shared = Arc::new(ClientShared {
            api: RetryingHttpClient::new(api, DEFAULT_MAX_RETRIES, SystemClock),
            streams: RetryingHttpClient::retrying_refusals_only(
                streams,
                MAX_OPEN_RETRIES,
                SystemClock,
            ),
            logger: config.logger,
            dynamic_config,
            dynamic_config_wait,
            telemetry,
            reporter,
            _gone: gone.drop_guard(),
        });
        let keeping_current =
            keep_dynamic_config_current(Arc::downgrade(&shared), tokio::time::sleep);
        runtime()?.tokio().spawn(keeping_current);
        Ok(Self { shared })
    }

    /// Starts a generation and returns at once. Its request is made in the background,
    /// with the client's JWT, and a failure to make it, or to get that JWT, is the
    /// generation's failure.
    pub fn generate(&self, request: GenerateRequest) -> Result<Generation, RuntimeUnavailable> {
        Generation::start(self.shared.clone(), request)
    }

    /// Reports the telemetry events the client has queued, for a short, bounded time,
    /// for a caller about to exit.
    pub async fn drain_telemetry(&self) {
        if let Some(reporter) = &self.shared.reporter {
            reporter.drain().await;
        }
    }
}

impl ClientShared {
    /// The client's dynamic config, for a generation that is about to start. It starts
    /// no fetch: it waits for the client's first one to end. No generation depends on
    /// the flags, so the wait is bounded: past it, this is every flag's default, and
    /// the fetch goes on for the generations to come.
    pub(super) async fn dynamic_config(&self) -> DynamicClientConfig {
        let fetched = self.dynamic_config.wait_for_first_fetch();
        if tokio::time::timeout(self.dynamic_config_wait, fetched)
            .await
            .is_err()
        {
            self.debug("the dynamic client config is not fetched yet".to_owned());
        }
        self.dynamic_config.get_now()
    }

    /// The client's dynamic config as it is now, without waiting.
    pub(super) fn dynamic_config_now(&self) -> DynamicClientConfig {
        self.dynamic_config.get_now()
    }

    /// Fetches the client's dynamic config, with the client's JWT, and replaces the one
    /// the client has. The client fails open: if the fetch fails, or its answer cannot
    /// be read, the client keeps the config it has.
    async fn refresh_dynamic_config(&self) {
        let config = match DynamicClientConfig::fetch(&self.api).await {
            Ok(config) => config,
            Err(error) => {
                self.debug(format!(
                    "the dynamic client config was not fetched: {error}"
                ));
                self.dynamic_config.get_now()
            }
        };
        self.debug(format!("dynamic client config: {config:?}"));
        self.dynamic_config.replace(config);
    }

    /// Opens a stream with the client's JWT and the request `headers`, and starts its
    /// generation with `start`. If the server refuses that JWT itself, as it does one
    /// it has revoked, the stream is opened once more with the JWT that replaces it.
    /// Logs the deprecation notice of the server's answer, if it sent one, and asks for
    /// the dynamic config to be fetched again if the answer says it is stale.
    pub(super) async fn open_stream(
        &self,
        headers: &HeaderMap,
        start: &Bytes,
    ) -> Result<GenerateStream, GenerateError> {
        let opened = GenerateStream::open(&self.streams, headers, start.clone()).await;
        if let Some(headers) = answer_headers(&opened) {
            deprecation::log_notice(self.logger.as_ref(), headers);
            self.dynamic_config.refetch_if_asked(headers);
        }
        opened
    }

    /// Queues `event` for the client's next report of telemetry events to the API.
    pub(super) fn report(&self, event: TelemetryEvent) {
        self.telemetry.push(event);
    }

    /// Logs `message` for whoever debugs the client.
    pub(super) fn debug(&self, message: String) {
        self.logger.log(LogLevel::Debug, message);
    }
}

/// Fetches the dynamic config of `client` at once, and again each time the config's
/// refresh interval has passed, which `sleep` waits out, or a part of the client asks
/// for a fetch, whichever comes first. Ends once the client and its generations are
/// gone, which it does not keep alive.
async fn keep_dynamic_config_current<Sleep, Slept>(client: Weak<ClientShared>, sleep: Sleep)
where
    Sleep: Fn(Duration) -> Slept,
    Slept: Future<Output = ()>,
{
    loop {
        let Some(shared) = client.upgrade() else {
            return;
        };
        shared.refresh_dynamic_config().await;
        let refresh_interval = shared.dynamic_config.get_now().refresh_interval();
        let dynamic_config = shared.dynamic_config.clone();
        drop(shared);
        tokio::select! {
            () = sleep(refresh_interval) => {}
            () = dynamic_config.wait_for_refetch_request() => {}
        }
    }
}

/// The headers of the server's answer to a request to open a stream, if it answered.
fn answer_headers(opened: &Result<GenerateStream, GenerateError>) -> Option<&HeaderMap> {
    match opened {
        Ok(stream) => Some(stream.response_headers()),
        Err(GenerateError::NotStarted { response, .. }) => Some(&response.headers),
        Err(_) => None,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Mutex;

    use reqwest::header::{HeaderName, HeaderValue};
    use tokio::sync::mpsc;

    use super::super::connection::start_frame;
    use super::super::testing::{DynamicConfigAnswer, FakeApi, Seen};
    use super::*;
    use crate::auth::Credential;
    use crate::logging::tests::discard;
    use crate::telemetry::test_event;

    /// A client of `api`.
    pub(crate) fn client_of(api: &FakeApi) -> InferenceClient {
        InferenceClient::new(config_of(api)).unwrap()
    }

    /// A client of `api` whose generations wait `dynamic_config_wait` for its first
    /// dynamic config.
    pub(in crate::generate) fn client_waiting_for_dynamic_config(
        api: &FakeApi,
        dynamic_config_wait: Duration,
    ) -> InferenceClient {
        InferenceClient::waiting_for_dynamic_config(config_of(api), dynamic_config_wait).unwrap()
    }

    /// What a client of `api` is made from: it authenticates with a key that the API
    /// mints a JWT for.
    pub(crate) fn config_of(api: &FakeApi) -> ClientConfig {
        let key = Credential::from("tml-test-key".to_owned());
        ClientConfig {
            base_url: Url::parse(&api.base_url).unwrap(),
            headers: HeaderMap::new(),
            credential_source: CredentialSource::ApiKey(key),
            logger: discard(),
            telemetry_enabled: true,
        }
    }

    /// What `client` shares with its generations.
    pub(in crate::generate) fn shared_of(client: &InferenceClient) -> &ClientShared {
        &client.shared
    }

    /// Waits for the fetch of its dynamic config that `client` started when it was made.
    async fn first_fetch_ended(client: &InferenceClient) {
        client.shared.dynamic_config.wait_for_first_fetch().await;
    }

    /// Keeps what is logged to it.
    #[derive(Default)]
    struct Records {
        logged: Mutex<Vec<(LogLevel, String)>>,
    }

    impl Logger for Records {
        fn log(&self, level: LogLevel, message: String) {
            self.logged.lock().unwrap().push((level, message));
        }
    }

    /// The flags reach a client by its fetches of them, the first of which the client
    /// starts when it is made, with its own JWT. A fetch that fails must leave the flags
    /// as they were: a client that fell back to the defaults whenever the server was
    /// unreachable would undo what the server had set.
    #[tokio::test]
    async fn a_refresh_replaces_the_dynamic_config_and_one_that_fails_keeps_it() {
        let unavailable = || DynamicConfigAnswer {
            status: 503,
            body: r#"{"detail": "unavailable"}"#,
        };
        let api = FakeApi::serve(Vec::new(), Vec::new).await;
        api.answer_dynamic_configs_with(vec![
            unavailable(),
            DynamicConfigAnswer {
                status: 200,
                body: r#"{"refresh_interval_sec": 60}"#,
            },
            unavailable(),
            DynamicConfigAnswer {
                status: 200,
                body: r#"{"refresh_interval_sec": 120}"#,
            },
        ]);
        let client = client_of(&api);

        // The first answer is to the fetch that the client starts when it is made.
        first_fetch_ended(&client).await;
        let mut intervals = vec![client.shared.dynamic_config.get_now().refresh_interval_sec];
        for _ in 0..3 {
            client.shared.refresh_dynamic_config().await;
            intervals.push(client.shared.dynamic_config.get_now().refresh_interval_sec);
        }

        assert_eq!(intervals, [300, 60, 60, 120]);
        let seen = api.seen();
        assert_eq!(
            seen.dynamic_config_headers[0]["x-api-key"],
            seen.minted_jwts[0]
        );
    }

    /// A client runs for days, and the flags are how the server changes what it does
    /// meanwhile. The client must keep fetching them, at the pace the server set, through
    /// fetches that fail, and must stop once nothing uses the client.
    #[tokio::test]
    async fn a_clients_dynamic_config_is_refreshed_at_its_interval_until_the_client_is_gone() {
        let api = FakeApi::serve(Vec::new(), Vec::new).await;
        api.answer_dynamic_configs_with(vec![
            DynamicConfigAnswer {
                status: 200,
                body: r#"{"refresh_interval_sec": 60}"#,
            },
            DynamicConfigAnswer {
                status: 503,
                body: r#"{"detail": "unavailable"}"#,
            },
            DynamicConfigAnswer {
                status: 200,
                body: r#"{"refresh_interval_sec": 120}"#,
            },
        ]);
        let client = client_of(&api);
        // The first answer is to the fetch that the client starts when it is made, after
        // which the client waits. What follows is kept current here, with no waiting.
        first_fetch_ended(&client).await;
        let (slept, mut sleeps) = mpsc::unbounded_channel();
        let sleep = move |interval: Duration| {
            let _ = slept.send(interval);
            std::future::ready(())
        };

        let keeping = keep_dynamic_config_current(Arc::downgrade(&client.shared), sleep);
        let keeping = tokio::spawn(keeping);

        assert_eq!(sleeps.recv().await, Some(Duration::from_secs(60)));
        assert_eq!(sleeps.recv().await, Some(Duration::from_secs(120)));
        drop(client);
        let ended = tokio::time::timeout(Duration::from_secs(10), keeping).await;
        assert!(
            ended.is_ok(),
            "the config of a client that is gone is still refreshed"
        );
    }

    /// A server that refuses a batch as too large has given the client a smaller batch
    /// size than it holds. A client that waited out its refresh interval to fetch the
    /// flag would have every full batch refused until then.
    #[tokio::test]
    async fn a_report_refused_as_stale_makes_the_client_fetch_its_config_again_at_once() {
        let api = FakeApi::serve(Vec::new(), Vec::new).await;
        api.refuse_telemetry();
        // The client then reports each event as it comes, without a flush interval to wait.
        api.answer_dynamic_configs_with(vec![DynamicConfigAnswer {
            status: 200,
            body: r#"{"telemetry_flush_interval_sec": 0}"#,
        }]);
        let client = client_of(&api);
        first_fetch_ended(&client).await;

        let reporter = client.shared.reporter.as_ref().unwrap();
        reporter.queue.push(test_event());

        api.wait_to_see(|seen| seen.dynamic_config_headers.len() == 2)
            .await;
    }

    /// The telemetry flags are only useful if a running client obeys them: a limit that
    /// the server sets must bound the reports of a client that is already running.
    #[tokio::test]
    async fn a_telemetry_limit_the_server_sets_bounds_the_clients_reports() {
        let api = FakeApi::serve(Vec::new(), Vec::new).await;
        api.answer_dynamic_configs_with(vec![DynamicConfigAnswer {
            status: 200,
            body: r#"{"telemetry_max_batch_size": 1}"#,
        }]);
        let client = client_of(&api);
        first_fetch_ended(&client).await;
        let telemetry = &client.shared.reporter.as_ref().unwrap().queue;

        // Both wait out the flush interval, so they are reported once the client is dropped.
        telemetry.push(test_event());
        telemetry.push(test_event());
        drop(client);

        let batch_sizes = |seen: &Seen| -> Vec<usize> {
            let batches = seen.telemetry_batches.iter();
            let sizes = batches.map(|batch| batch.body["events"].as_array().unwrap().len());
            sizes.collect()
        };
        let reported = |seen: &Seen| batch_sizes(seen).iter().sum::<usize>() == 2;
        let seen = api.wait_to_see(reported).await;
        assert_eq!(batch_sizes(&seen), [1, 1]);
    }

    /// These headers are the only way the server tells a caller that what it uses is
    /// going away. A client that dropped them would leave the caller to find out when
    /// it stops working.
    #[tokio::test]
    async fn a_deprecation_notice_from_the_server_is_logged_at_its_level() {
        let api = FakeApi::serve(Vec::new(), Vec::new).await;
        api.answer_streams_with(HeaderMap::from_iter([
            (
                HeaderName::from_static("x-deprecation-note"),
                HeaderValue::from_static("this version stops working on 1 March"),
            ),
            (
                HeaderName::from_static("x-deprecation-level"),
                HeaderValue::from_static("error"),
            ),
        ]));
        let records = Arc::new(Records::default());
        let client = InferenceClient::new(ClientConfig {
            logger: records.clone(),
            ..config_of(&api)
        })
        .unwrap();

        let start = start_frame(proto::StartGenerate::default()).unwrap();
        let opened = client.shared.open_stream(&HeaderMap::new(), &start).await;

        assert!(opened.is_ok(), "{:?}", opened.err());
        let notice = "Deprecation notice: this version stops working on 1 March".to_owned();
        let logged = records.logged.lock().unwrap();
        assert!(logged.contains(&(LogLevel::Error, notice)), "{logged:?}");
    }
}
