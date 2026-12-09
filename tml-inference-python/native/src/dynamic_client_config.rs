//! The flags the server sets for a client, which can change while the client runs:
//! [`DynamicClientConfig`], kept for the client's parts in a [`SharedDynamicClientConfig`].

use std::sync::Arc;
use std::time::Duration;

use reqwest::header::{HeaderMap, HeaderName, HeaderValue, ACCEPT, CONTENT_TYPE};
use serde::Deserialize;
use tokio::sync::{watch, Notify};

use crate::http::retry::{ApiRequest, AsApiError};
use crate::http::{ApiError, HttpClient, Method, Request, Response, StatusCode};

const DYNAMIC_CONFIG_PATH: &str = "/api/v1/inference/client/dynamic_config";

/// The least a client waits before it fetches its config again on its own. A fetch the
/// server asks for is made at once.
const MIN_REFRESH_INTERVAL: Duration = Duration::from_secs(10);

/// A response to a client may carry this header with the value `true` to say that the
/// flags the client holds are stale, which asks it to fetch them again without waiting out
/// its refresh interval. A client acts on it in the answers to its telemetry reports and
/// to its requests to open a stream.
pub const REFETCH_DYNAMIC_CONFIG: HeaderName = HeaderName::from_static("x-refetch-dynamic-config");

/// Server-side flags resolved for the caller and its version of the SDK. The server can
/// change them at any time, so a client fetches them again as it runs.
///
/// The server sends only the flags it sets, and may send flags that a later version of
/// the SDK added: a flag it leaves out has its default here, and a flag this version
/// does not know is skipped.
///
/// Every flag must have a default in the [`Default`] below, or be an `Option`. The
/// server's answer can be an empty object, and the default is also the config of a client
/// that has no answer from the server.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(default)]
pub struct DynamicClientConfig {
    /// How many seconds a client waits before it fetches this config again on its own.
    pub refresh_interval_sec: u64,
    /// How many seconds a client waits, once it has a telemetry event to report, before
    /// it reports the events it then has. At 0, events are reported as they come.
    pub telemetry_flush_interval_sec: u64,
    /// The most telemetry events that one report holds. At 0, the client's telemetry is
    /// off.
    pub telemetry_max_batch_size: usize,
    /// The most telemetry events that wait to be reported. An event beyond them is
    /// dropped.
    pub telemetry_max_queue_size: usize,
    /// How many seconds a generation that has had its last event waits for the server
    /// to end its stream, before it drops the stream itself. At 0 or less, it waits
    /// for as long as the server takes.
    pub stream_end_deadline_sec: i64,
}

impl Default for DynamicClientConfig {
    fn default() -> Self {
        Self {
            refresh_interval_sec: 300,
            telemetry_flush_interval_sec: 10,
            telemetry_max_batch_size: 100,
            telemetry_max_queue_size: 10_000,
            stream_end_deadline_sec: 0,
        }
    }
}

impl DynamicClientConfig {
    /// How long a client waits before it fetches this config again on its own: what
    /// `refresh_interval_sec` says, but no less than [`MIN_REFRESH_INTERVAL`], so that
    /// no value the server sets makes its clients fetch without pause. A fetch the
    /// server asks for is made at once.
    pub fn refresh_interval(&self) -> Duration {
        Duration::from_secs(self.refresh_interval_sec).max(MIN_REFRESH_INTERVAL)
    }

    /// How long a generation that has had its last event waits for the server to end
    /// its stream: what `stream_end_deadline_sec` says, or `None` for a wait without a
    /// deadline.
    pub fn stream_end_deadline(&self) -> Option<Duration> {
        let seconds = u64::try_from(self.stream_end_deadline_sec).ok()?;
        if seconds == 0 {
            return None;
        }
        Some(Duration::from_secs(seconds))
    }

    /// Fetches the flags through `http`, which authenticates the request as the
    /// caller. A server that does not have the endpoint answers 404: the flags are
    /// then their defaults.
    pub(crate) async fn fetch<C>(http: &C) -> Result<Self, C::Error>
    where
        C: HttpClient<Request = ApiRequest, Response = Response>,
        C::Error: AsApiError + From<ApiError>,
    {
        let request = Request::new(Method::POST, DYNAMIC_CONFIG_PATH)
            .expect("the dynamic config path starts with `/`")
            .header(ACCEPT, HeaderValue::from_static("application/json"))
            .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .body("{}");
        // A client fetches its flags again at their interval, so a fetch that fails
        // is not retried.
        let request = ApiRequest::from(request).max_retries(0);
        let response = match http.send(request).await {
            Ok(response) => response,
            Err(error) if is_not_found(&error) => return Ok(Self::default()),
            Err(error) => return Err(error),
        };
        serde_json::from_slice(&response.body)
            .map_err(|_| ApiError::ResponseValidation(Box::new(response)).into())
    }
}

/// A client's dynamic config as its last fetch left it, for the parts of the client that
/// read it while it is fetched again. Its clones share one config.
#[derive(Clone, Default)]
pub struct SharedDynamicClientConfig {
    /// `None` until the first fetch has ended, whether it got a config or not.
    current: Arc<watch::Sender<Option<DynamicClientConfig>>>,
    /// Wakes whoever fetches the config when a part of the client asks for a fetch now.
    /// A request made while no one waits is kept for the next wait.
    refetch_requested: Arc<Notify>,
}

impl SharedDynamicClientConfig {
    /// The config as it is now, without waiting: what the last fetch left, or every
    /// flag's default until a fetch has got one.
    pub fn get_now(&self) -> DynamicClientConfig {
        self.current.borrow().clone().unwrap_or_default()
    }

    /// Replaces the config with `config`, what a fetch that has ended leaves.
    pub fn replace(&self, config: DynamicClientConfig) {
        self.current.send_replace(Some(config));
    }

    /// Waits until the first fetch has ended, whether it got a config or not.
    pub async fn wait_for_first_fetch(&self) {
        let mut current = self.current.subscribe();
        // Never fails: the sender is held by `self`.
        let _ = current.wait_for(Option::is_some).await;
    }

    /// Asks for the config to be fetched again now, without waiting out its refresh
    /// interval.
    pub fn request_refetch(&self) {
        self.refetch_requested.notify_one();
    }

    /// [Asks for a refetch](Self::request_refetch) if `headers`, those of an answer of the
    /// server, say that the config is stale.
    pub fn refetch_if_asked(&self, headers: &HeaderMap) {
        let asked = headers
            .get(REFETCH_DYNAMIC_CONFIG)
            .map(HeaderValue::as_bytes);
        if asked == Some(b"true") {
            self.request_refetch();
        }
    }

    /// Waits until a [refetch is requested](Self::request_refetch), for whoever fetches
    /// the config.
    pub async fn wait_for_refetch_request(&self) {
        self.refetch_requested.notified().await;
    }
}

/// Whether `error` is the server's answer that it has no such endpoint.
fn is_not_found(error: &impl AsApiError) -> bool {
    matches!(error.as_api_error(), Some(ApiError::Status(response))
        if response.status == StatusCode::NOT_FOUND)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use reqwest::header::HeaderMap;

    use super::*;
    use crate::generate::testing::{DynamicConfigAnswer, FakeApi};
    use crate::http::retry::RetryingHttpClient;
    use crate::http::{
        ClientConnectionPoolType, ClientConnectionRegistry, HttpClientConfig, PooledHttpClient, Url,
    };
    use crate::time::SystemClock;

    /// A client that sends to `api`.
    fn http_of(api: &FakeApi) -> RetryingHttpClient<PooledHttpClient> {
        let http = ClientConnectionRegistry::global().get(HttpClientConfig {
            base_url: Url::parse(&api.base_url).unwrap(),
            pool_type: ClientConnectionPoolType::Stream,
            headers: HeaderMap::new(),
            timeout: Duration::from_secs(5),
        });
        RetryingHttpClient::new(http, 0, SystemClock)
    }

    /// The server sends only the flags it sets, down to an empty object. A flag without
    /// a default would make every answer that leaves it out unparseable, for every client
    /// of the version that added it.
    #[test]
    fn an_empty_object_parses_to_the_default_flags() {
        let config: DynamicClientConfig = serde_json::from_str("{}").unwrap();

        assert_eq!(config, DynamicClientConfig::default());
    }

    /// The server adds a flag without waiting for the SDKs already released, so each of
    /// them is sent flags it does not know. One that failed on such a flag would stop
    /// working the day the flag is set.
    #[tokio::test]
    async fn the_flags_are_fetched_and_unknown_ones_are_skipped() {
        let api = FakeApi::serve(Vec::new(), Vec::new).await;
        api.answer_dynamic_configs_with(vec![DynamicConfigAnswer {
            status: 200,
            body: r#"{"refresh_interval_sec": 60, "a_flag_of_a_later_version": true}"#,
        }]);

        let config = DynamicClientConfig::fetch(&http_of(&api)).await;

        let expected = DynamicClientConfig {
            refresh_interval_sec: 60,
            ..Default::default()
        };
        assert_eq!(config.unwrap(), expected);
    }

    /// A released SDK also reaches servers that do not have the endpoint. It must run
    /// against them as it would with no flag set, not fail.
    #[tokio::test]
    async fn a_server_without_the_endpoint_gives_the_default_flags() {
        let api = FakeApi::serve(Vec::new(), Vec::new).await;
        api.answer_dynamic_configs_with(vec![DynamicConfigAnswer {
            status: 404,
            body: r#"{"detail": "Not Found"}"#,
        }]);

        let config = DynamicClientConfig::fetch(&http_of(&api)).await;

        assert_eq!(config.unwrap(), DynamicClientConfig::default());
    }
}
