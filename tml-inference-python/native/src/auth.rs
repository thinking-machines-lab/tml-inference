//! JWT authentication for the crate's native requests.
//!
//! The SDK authenticates its requests with a short-lived JWT, which the server mints
//! in exchange for the caller's credential. This module makes that exchange, and its
//! [`JwtAuthProvider`] keeps the JWT and decides when to exchange for another.

mod client;
mod credential;
mod exchange;
mod jwt;

use std::error::Error;
use std::fmt;
use std::future::Future;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::Duration;

use tokio::task::AbortHandle;

use crate::http::retry::{RetryingHttpClient, DEFAULT_MAX_RETRIES};
use crate::http::{ApiError, PooledHttpClient, StatusCode};
use crate::logging::{LogLevel, Logger};
use crate::time::{Clock, SystemClock};
pub use client::{AuthedHttpClient, AuthedRequestError};
pub use credential::{Credential, CredentialAuthenticator, CredentialError, CredentialSource};
pub use exchange::HttpTokenExchange;
pub use jwt::Jwt;

#[cfg(test)]
pub(crate) use jwt::tests::jwt as test_jwt;

/// A cached JWT with this much runway or less is refreshed before it is returned.
const REFRESH_ON_DEMAND: Duration = Duration::from_secs(60);
/// The longest that the background refresh waits after a failed exchange; see
/// [`retry_delay`].
const RETRY_DELAY: Duration = Duration::from_secs(60);

/// Obtains a fresh JWT from the server.
pub trait TokenExchange: Send + Sync + 'static {
    /// Exchanges the caller's credential for a JWT. An error is final for this call:
    /// the caller decides whether and when to try again.
    fn exchange(&self) -> impl Future<Output = Result<Jwt, AuthError>> + Send;
}

/// An authenticator allows obtaining or replacing an authentication token that can be used
/// to authenticate a given API request.
pub trait Authenticator: Send + Sync + 'static {
    /// Returns a token to send now.
    fn token(&self) -> impl Future<Output = Result<Credential, AuthError>> + Send;

    /// Returns a replacement for `rejected`, a token that the server refused as
    /// invalid. Returns `None` if the authenticator has no other token to offer.
    fn replace(
        &self,
        rejected: &Credential,
    ) -> impl Future<Output = Result<Option<Credential>, AuthError>> + Send;
}

/// Why no JWT could be obtained.
#[derive(Debug, Clone)]
pub enum AuthError {
    /// The credential could not be read from its source.
    Credential(CredentialError),
    /// The credential cannot be sent as a header value.
    UnsendableCredential,
    /// The exchange's request failed: no response, a non-2xx status, or a 2xx
    /// response without a JWT.
    Api(ApiError),
}

impl fmt::Display for AuthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Credential(error) => write!(f, "{error}"),
            Self::UnsendableCredential => {
                write!(f, "the credential cannot be sent as a header value")
            }
            Self::Api(error) => write!(f, "the token exchange failed: {error}"),
        }
    }
}

impl Error for AuthError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Credential(error) => Some(error),
            Self::Api(error) => Some(error),
            Self::UnsendableCredential => None,
        }
    }
}

impl AuthError {
    /// The HTTP client's error, when the exchange's request is what failed.
    pub fn api_error(&self) -> Option<&ApiError> {
        match self {
            Self::Api(error) => Some(error),
            Self::Credential(_) | Self::UnsendableCredential => None,
        }
    }

    /// Whether the error is due to a rejected credential, meaning that
    /// retrying with the same credential will not help and a new
    /// credential should be obtained before retrying.
    pub fn is_rejection(&self) -> bool {
        matches!(self, Self::Api(ApiError::Status(response))
            if response.status == StatusCode::UNAUTHORIZED)
    }
}

impl From<CredentialError> for AuthError {
    fn from(error: CredentialError) -> Self {
        Self::Credential(error)
    }
}

impl From<ApiError> for AuthError {
    fn from(error: ApiError) -> Self {
        Self::Api(error)
    }
}

/// The exchange of a caller's credential for a JWT. Its client sends the credential
/// with the request and retries it.
pub type CredentialTokenExchange = HttpTokenExchange<
    RetryingHttpClient<AuthedHttpClient<PooledHttpClient, CredentialAuthenticator>>,
>;

impl CredentialTokenExchange {
    /// The exchange of the credential from `source` with the API that `http` sends to.
    pub fn for_credential_source(http: PooledHttpClient, source: CredentialSource) -> Self {
        let auth = CredentialAuthenticator::new(source, SystemClock);
        let http = AuthedHttpClient::new(http, auth);
        let http = RetryingHttpClient::new(http, DEFAULT_MAX_RETRIES, SystemClock);
        Self::new(http)
    }
}

/// Handles caching and refreshing of JWT. Safe to clone, as all clones
/// share the same underlying cache and state.
///
/// A background loop refreshes the JWT halfway through its lifetime. The loop is
/// spawned by the first successful [`token`](Self::token) call, on that call's
/// runtime, and stops on [`close`](Self::close) or when the last clone is dropped.
pub struct JwtAuthProvider<E> {
    shared: Arc<Shared<E>>,
}

/// State shared by all clones of a provider.
struct Shared<E> {
    /// The token exchange used to obtain new JWTs. Its lock is held for the duration
    /// of an exchange to ensure only one runs at a time so that if multiple callers
    /// ask for a new JWT at once, we run only one exchange rather than one per request.
    /// Callers that waited for an exchange that failed share its failure.
    exchange: tokio::sync::Mutex<E>,

    /// Manages the cached JWT and the refresh loop's state. Only use methods on the
    /// State struct. External callers must NEVER lock the mutex held by this field to
    /// avoid deadlocks.
    state: State,
}

impl<E> Shared<E> {
    /// Returns the cached JWT if it has more than `margin` of runway left.
    fn cached_with_runway(&self, margin: Duration) -> Option<Credential> {
        self.state.jwt_outlasting(margin)
    }

    /// Caches a new JWT and returns the credential it contains.
    fn store(&self, jwt: Jwt) -> Credential {
        let credential = jwt.credential().clone();
        self.state.set_jwt(jwt);
        credential
    }
}

impl<E: TokenExchange> Shared<E> {
    /// Runs one exchange with `exchange`, which the caller has locked. A failure is
    /// recorded so that the callers waiting for that lock can share it.
    async fn exchange(&self, exchange: &E) -> Result<Jwt, AuthError> {
        let outcome = exchange.exchange().await;
        if let Err(error) = &outcome {
            self.state.record_failure(error);
        }
        outcome
    }

    /// Runs an exchange, unless one has failed since the caller read `failures_seen`
    /// from [`State::failures`]. The caller has locked `exchange`.
    ///
    /// A caller that waited for the lock while another caller's exchange failed
    /// returns that failure instead of exchanging again. Otherwise every waiting
    /// caller would repeat the same failing request in turn.
    async fn exchange_unless_failed_since(
        &self,
        exchange: &E,
        failures_seen: u64,
    ) -> Result<Jwt, AuthError> {
        match self.state.failure_since(failures_seen) {
            Some(error) => Err(error),
            None => self.exchange(exchange).await,
        }
    }
}

/// Holds the cached JWT, the background refresh loop's state and the mutex to protect them.
/// The mutex is held only to ensure no data races internally when replacing or accessing that state
/// and should not be used to protect against broader concurrent operations.
struct State {
    inner: Mutex<Inner>,
    /// A clock injected to make testing easier.
    clock: Box<dyn Clock>,
    /// Takes the warnings about exchanges that failed without failing a caller.
    logger: Arc<dyn Logger>,
}

#[derive(Default)]
struct Inner {
    /// The cached JWT, returned to callers until it nears expiry or the server
    /// rejects it.
    jwt: Option<Jwt>,
    /// How many JWTs have been cached.
    stores: u64,
    refresh: Refresh,
    /// How many exchanges have failed.
    failures: u64,
    /// The most recent exchange failure. Cleared when an exchange succeeds.
    last_failure: Option<AuthError>,
    /// Whether the latest failure still has to be logged for a caller that falls back
    /// on the cached JWT.
    fallback_unreported: bool,
    /// Whether the warning about a JWT without a readable expiry has been logged.
    no_expiry_reported: bool,
}

/// The background refresh loop's state.
#[derive(Default)]
enum Refresh {
    /// No loop is running. The next successful on-demand exchange starts one.
    #[default]
    Idle,
    Running(AbortHandle),
    /// The provider is closed. The cached JWT is still returned, but no loop is
    /// started again.
    Closed,
}

/// What is cached after [`State::drop_rejected`].
enum AfterRejection {
    /// A JWT other than the rejected one.
    Cached(Credential),
    /// Nothing. Holds how many JWTs had been cached and how many exchanges had
    /// failed at the moment the rejected JWT was dropped.
    Empty {
        stores_seen: u64,
        failures_seen: u64,
    },
}

impl State {
    fn new(clock: impl Clock, logger: Arc<dyn Logger>) -> Self {
        Self {
            inner: Mutex::default(),
            clock: Box::new(clock),
            logger,
        }
    }

    /// Helper to lock access to inner state. NEVER call this method outside of
    /// State methods to ensure no deadlocks with the token exchange mutex.
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The cached JWT, if it has more than `margin` of runway left.
    fn jwt_outlasting(&self, margin: Duration) -> Option<Credential> {
        let now = self.clock.now();
        let inner = self.lock();
        let jwt = inner.jwt.as_ref()?;
        jwt.outlasts(margin, now).then(|| jwt.credential().clone())
    }

    /// Drops the cached JWT if it is `rejected`, and reports what is cached after
    /// that. The counts are read under the same lock as the drop, so a JWT cached or
    /// an exchange that fails at any point after the drop is counted after them.
    fn drop_rejected(&self, rejected: &Credential) -> AfterRejection {
        let mut inner = self.lock();
        inner.jwt.take_if(|jwt| jwt.credential() == rejected);
        match &inner.jwt {
            Some(jwt) => AfterRejection::Cached(jwt.credential().clone()),
            None => AfterRejection::Empty {
                stores_seen: inner.stores,
                failures_seen: inner.failures,
            },
        }
    }

    /// The cached JWT, if it was cached since the count of cached JWTs was `seen`.
    fn jwt_stored_since(&self, seen: u64) -> Option<Credential> {
        let inner = self.lock();
        let jwt = inner.jwt.as_ref().filter(|_| inner.stores > seen)?;
        Some(jwt.credential().clone())
    }

    /// Caches `jwt` and clears the last failure.
    fn set_jwt(&self, jwt: Jwt) {
        let without_expiry = jwt.runway(self.clock.now()).is_none();
        let first_without_expiry = {
            let mut inner = self.lock();
            inner.jwt = Some(jwt);
            inner.stores += 1;
            inner.last_failure = None;
            without_expiry && !std::mem::replace(&mut inner.no_expiry_reported, true)
        };
        // A JWT without a readable expiry is never returned from the cache, so every
        // call exchanges. Logged once: the cause is the format of the server's JWTs.
        if first_without_expiry {
            let warning = "The server's JWT has no readable expiry, so it cannot be \
                           cached: every request exchanges for a new one";
            self.logger.log(LogLevel::Warning, warning.to_owned());
        }
    }

    /// How many exchanges have failed so far.
    fn failures(&self) -> u64 {
        self.lock().failures
    }

    fn record_failure(&self, error: &AuthError) {
        let mut inner = self.lock();
        inner.failures += 1;
        inner.last_failure = Some(error.clone());
        inner.fallback_unreported = true;
    }

    /// Logs `error`, the failure of an on-demand refresh, for a caller that falls back
    /// on the cached JWT. Logged once per failure, however many callers fall back on
    /// it.
    fn log_fallback(&self, error: &AuthError) {
        let first = std::mem::take(&mut self.lock().fallback_unreported);
        if first {
            let warning = format!("On-demand JWT refresh failed: {error}");
            self.logger.log(LogLevel::Warning, warning);
        }
    }

    /// The latest failure, if an exchange has failed since [`failures`](Self::failures)
    /// was `seen` and none has succeeded after it.
    fn failure_since(&self, seen: u64) -> Option<AuthError> {
        let inner = self.lock();
        inner
            .last_failure
            .as_ref()
            .filter(|_| inner.failures > seen)
            .cloned()
    }

    /// Spawns `refresh_loop` on the current runtime, unless a loop is already running
    /// or the provider is closed. Spawning only schedules the task, so no part of the
    /// loop runs while the lock is held.
    fn start_refresh_loop(&self, refresh_loop: impl Future<Output = ()> + Send + 'static) {
        let mut inner = self.lock();
        if matches!(inner.refresh, Refresh::Idle) {
            inner.refresh = Refresh::Running(tokio::spawn(refresh_loop).abort_handle());
        }
    }

    /// Marks the refresh loop as stopped when it exits by itself, so that the next
    /// successful on-demand exchange starts a new one. Has no effect if the provider
    /// has been closed.
    fn refresh_loop_ended(&self) {
        let mut inner = self.lock();
        if matches!(inner.refresh, Refresh::Running(_)) {
            inner.refresh = Refresh::Idle;
        }
    }

    /// Stops the refresh loop permanently.
    fn stop_refresh_loop(&self) {
        let mut inner = self.lock();
        if let Refresh::Running(task) = &inner.refresh {
            task.abort();
        }
        inner.refresh = Refresh::Closed;
    }

    #[cfg(test)]
    fn refresh_loop_running(&self) -> bool {
        matches!(self.lock().refresh, Refresh::Running(_))
    }
}

impl Drop for State {
    /// Aborts the refresh loop when the provider's last clone is dropped.
    fn drop(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(PoisonError::into_inner);
        if let Refresh::Running(task) = &inner.refresh {
            task.abort();
        }
    }
}

impl<E> Clone for JwtAuthProvider<E> {
    fn clone(&self) -> Self {
        Self {
            shared: self.shared.clone(),
        }
    }
}

impl<E: TokenExchange> JwtAuthProvider<E> {
    /// Creates a provider with an empty cache; the first [`token`](Self::token) call
    /// runs an exchange. `clock` supplies the current time for expiry checks.
    pub fn new(exchange: E, clock: impl Clock, logger: Arc<dyn Logger>) -> Self {
        Self {
            shared: Arc::new(Shared {
                exchange: tokio::sync::Mutex::new(exchange),
                state: State::new(clock, logger),
            }),
        }
    }

    /// Returns a JWT to send now.
    ///
    /// Returns the cached JWT while it has more than a minute of runway
    /// ([`REFRESH_ON_DEMAND`]), without waiting for any exchange in flight. Otherwise
    /// runs a fresh exchange, whose result, success or failure, is shared with every
    /// caller that asks meanwhile. If that exchange fails for a reason other than a
    /// rejected credential, the cached JWT is returned until it expires: only the
    /// server, not a transient failure, decides whether it is still valid.
    pub async fn token(&self) -> Result<Credential, AuthError> {
        let shared = &self.shared;
        if let Some(jwt) = shared.cached_with_runway(REFRESH_ON_DEMAND) {
            return Ok(jwt);
        }
        let failures_seen = shared.state.failures();
        let exchange = shared.exchange.lock().await;
        // Another caller may have exchanged while this one waited for the lock.
        if let Some(jwt) = shared.cached_with_runway(REFRESH_ON_DEMAND) {
            return Ok(jwt);
        }
        match shared
            .exchange_unless_failed_since(&exchange, failures_seen)
            .await
        {
            Ok(jwt) => Ok(self.store_and_refresh(jwt)),
            Err(error) if error.is_rejection() => Err(error),
            Err(error) => match shared.cached_with_runway(Duration::ZERO) {
                Some(jwt) => {
                    shared.state.log_fallback(&error);
                    Ok(jwt)
                }
                None => Err(error),
            },
        }
    }

    /// A replacement for `rejected`, a JWT the server refused as invalid before its
    /// expiry.
    ///
    /// `rejected` is dropped from the cache at once, so [`token`](Self::token) does
    /// not return it again, even if the exchange for its replacement fails.
    /// Exchanges only if no other caller already replaced it, so concurrent
    /// rejections of one JWT cost one exchange, whether it succeeds or fails. Like
    /// [`token`](Self::token), a successful exchange starts the refresh loop if none
    /// is running.
    pub async fn replace(&self, rejected: &Credential) -> Result<Credential, AuthError> {
        let shared = &self.shared;
        match shared.state.drop_rejected(rejected) {
            AfterRejection::Cached(jwt) => Ok(jwt),
            AfterRejection::Empty {
                stores_seen,
                failures_seen,
            } => {
                let exchange = shared.exchange.lock().await;
                // Another caller may have replaced it while this one waited for the
                // lock. The store count detects that. Comparing the JWTs would not: a
                // server can mint the same JWT twice within one second, so the
                // replacement may equal `rejected`.
                if let Some(jwt) = shared.state.jwt_stored_since(stores_seen) {
                    return Ok(jwt);
                }
                let jwt = shared
                    .exchange_unless_failed_since(&exchange, failures_seen)
                    .await?;
                Ok(self.store_and_refresh(jwt))
            }
        }
    }

    /// Caches `jwt`, which an on-demand exchange obtained, and starts the refresh loop
    /// for it on the caller's runtime, unless a loop is already running or the
    /// provider is closed.
    fn store_and_refresh(&self, jwt: Jwt) -> Credential {
        let shared = &self.shared;
        let delay = refresh_delay(&jwt);
        let credential = shared.store(jwt);
        let refresh_loop = refresh_loop(Arc::downgrade(shared), delay);
        shared.state.start_refresh_loop(refresh_loop);
        credential
    }

    /// Stops the background refresh. The cached JWT is still returned afterwards, and
    /// on-demand exchanges still refresh it, so a final request during shutdown can
    /// authenticate, but no refresh loop is started again.
    pub fn close(&self) {
        self.shared.state.stop_refresh_loop();
    }

    #[cfg(test)]
    fn refresh_loop_running(&self) -> bool {
        self.shared.state.refresh_loop_running()
    }
}

impl<E: TokenExchange> Authenticator for JwtAuthProvider<E> {
    async fn token(&self) -> Result<Credential, AuthError> {
        JwtAuthProvider::token(self).await
    }

    async fn replace(&self, rejected: &Credential) -> Result<Option<Credential>, AuthError> {
        JwtAuthProvider::replace(self, rejected).await.map(Some)
    }
}

/// Refreshes the JWT, first after `delay` and then halfway through each JWT's
/// lifetime, until the provider is closed or its last clone is dropped.
///
/// The loop holds a strong reference to the provider only during an exchange, so an
/// exchange in flight when the last clone is dropped finishes before the loop ends.
/// It exchanges under the same lock as an on-demand exchange, so the two never run
/// concurrently. Callers that get the cached JWT do not take that lock and never
/// wait for a refresh.
async fn refresh_loop<E: TokenExchange>(provider: Weak<Shared<E>>, mut delay: Duration) {
    // Whether the previous refresh failed. The first failure in a row is logged as a
    // warning and each retry after it at debug level.
    let mut failing = false;
    loop {
        tokio::time::sleep(delay).await;
        let Some(shared) = provider.upgrade() else {
            return;
        };
        let exchange = shared.exchange.lock().await;
        delay = match shared.exchange(&exchange).await {
            Ok(jwt) => {
                failing = false;
                let delay = refresh_delay(&jwt);
                shared.store(jwt);
                delay
            }
            // Retry a rejected credential only until on-demand refresh takes over
            // near expiry; its next successful exchange starts a new loop.
            Err(error)
                if error.is_rejection()
                    && shared
                        .cached_with_runway(REFRESH_ON_DEMAND + RETRY_DELAY)
                        .is_none() =>
            {
                let warning = format!("JWT refresh rejected, stopping background refresh: {error}");
                shared.state.logger.log(LogLevel::Warning, warning);
                shared.state.refresh_loop_ended();
                return;
            }
            Err(error) => {
                let level = if failing {
                    LogLevel::Debug
                } else {
                    LogLevel::Warning
                };
                let delay = retry_delay();
                let retry_in = delay.as_secs();
                let message = format!("JWT refresh failed, retrying in {retry_in}s: {error}");
                shared.state.logger.log(level, message);
                failing = true;
                delay
            }
        };
    }
}

/// How long after receipt to refresh a JWT: half its lifetime, with 10% of jitter so
/// many clients do not refresh in step. Both claims come from the server, so local
/// clock skew cannot shorten the delay. A JWT without a usable lifetime is refreshed
/// after [`retry_delay`].
fn refresh_delay(jwt: &Jwt) -> Duration {
    match jwt.lifetime() {
        Some(lifetime) => lifetime.mul_f64(fastrand::f64().mul_add(0.1, 0.45)),
        None => retry_delay(),
    }
}

/// How long the background refresh waits after a failed exchange: [`RETRY_DELAY`],
/// less up to a quarter as jitter so that many clients do not retry in step.
fn retry_delay() -> Duration {
    RETRY_DELAY.mul_f64(1.0 - 0.25 * fastrand::f64())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::routing::post;
    use axum::Router;
    use bytes::Bytes;
    use reqwest::header::HeaderMap;
    use tokio::sync::Notify;
    use tokio::time::Instant;

    use super::jwt::tests::jwt;
    use super::*;
    use crate::http::{
        ClientConnectionPoolType, ClientConnectionRegistry, HttpClientConfig, Method, RequestLine,
        Response, Url,
    };
    use crate::logging::tests::discard;
    use crate::time::tests::PausedClock;

    /// Serves a token endpoint that answers every exchange with `body`.
    async fn serve(body: &'static str) -> String {
        let app = Router::new().route("/api/v1/auth/token", post(move || async move { body }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        base_url
    }

    /// An exchange of `api_key` with the token endpoint at `base_url`.
    fn exchange(base_url: &str, api_key: &str) -> CredentialTokenExchange {
        let config = HttpClientConfig {
            base_url: Url::parse(base_url).unwrap(),
            pool_type: ClientConnectionPoolType::Auth,
            headers: HeaderMap::new(),
            timeout: Duration::from_secs(5),
        };
        let http = ClientConnectionRegistry::global().get(config);
        let source = CredentialSource::ApiKey(Credential::from(api_key.to_owned()));
        CredentialTokenExchange::for_credential_source(http, source)
    }

    /// An answer the SDK cannot read may still hold a JWT, so the error that
    /// reports it must not carry the body into messages and logs.
    #[tokio::test]
    async fn an_unreadable_answer_is_an_error_without_the_body() {
        let base_url = serve(r#"{"token":"secret-jwt"}"#).await;

        let error = exchange(&base_url, "tml-key").exchange().await.unwrap_err();

        assert!(
            matches!(error, AuthError::Api(ApiError::ResponseValidation(_))),
            "{error}"
        );
        assert!(!format!("{error} {error:?}").contains("secret-jwt"));
    }

    const HOUR: Duration = Duration::from_secs(3600);

    /// A scripted exchange: mints JWTs of the chosen lifetime, or fails the chosen
    /// way, and counts its calls.
    #[derive(Clone, Default)]
    struct FakeExchange {
        state: Arc<FakeState>,
    }

    #[derive(Default)]
    struct FakeState {
        /// The clock that timestamps the minted JWTs and that the provider checks
        /// their expiry against.
        clock: PausedClock,
        reply: Mutex<Reply>,
        exchanges: AtomicUsize,
        exchanged: Notify,
    }

    #[derive(Clone, Copy)]
    enum Reply {
        Mint(Duration),
        Reject,
        Fail,
        /// Never returns.
        Stall,
    }

    impl Default for Reply {
        fn default() -> Self {
            Self::Mint(HOUR)
        }
    }

    impl FakeExchange {
        fn minting(lifetime: Duration) -> Self {
            let fake = Self::default();
            fake.mint(lifetime);
            fake
        }

        fn mint(&self, lifetime: Duration) {
            *self.state.reply.lock().unwrap() = Reply::Mint(lifetime);
        }

        fn reject(&self) {
            *self.state.reply.lock().unwrap() = Reply::Reject;
        }

        fn fail(&self) {
            *self.state.reply.lock().unwrap() = Reply::Fail;
        }

        fn stall(&self) {
            *self.state.reply.lock().unwrap() = Reply::Stall;
        }

        fn exchanges(&self) -> usize {
            self.state.exchanges.load(Ordering::SeqCst)
        }

        /// Waits until `count` exchanges have happened. Idle while waiting, so the
        /// paused clock advances to the refresh loop's next wake-up.
        async fn exchanged(&self, count: usize) {
            while self.exchanges() < count {
                self.state.exchanged.notified().await;
            }
        }
    }

    /// The error of an exchange that got `status` from the server.
    fn answered(status: StatusCode, body: &'static str) -> AuthError {
        AuthError::from(ApiError::Status(Box::new(Response {
            request: RequestLine {
                method: Method::POST,
                base_url: "https://inference.example".to_owned(),
                path: "/api/v1/auth/token".to_owned(),
            },
            status,
            headers: HeaderMap::new(),
            body: Bytes::from_static(body.as_bytes()),
        })))
    }

    impl TokenExchange for FakeExchange {
        async fn exchange(&self) -> Result<Jwt, AuthError> {
            let reply = *self.state.reply.lock().unwrap();
            self.state.exchanges.fetch_add(1, Ordering::SeqCst);
            self.state.exchanged.notify_one();
            // Overlapping callers all see the exchange in flight.
            tokio::task::yield_now().await;
            match reply {
                Reply::Mint(lifetime) => {
                    let issued = self.state.clock.now();
                    Ok(Jwt::from(jwt(issued, issued + lifetime)))
                }
                Reply::Reject => Err(answered(StatusCode::UNAUTHORIZED, "no")),
                Reply::Fail => Err(answered(StatusCode::SERVICE_UNAVAILABLE, "unreachable")),
                Reply::Stall => std::future::pending().await,
            }
        }
    }

    fn provider(fake: &FakeExchange) -> JwtAuthProvider<FakeExchange> {
        JwtAuthProvider::new(fake.clone(), fake.state.clock, discard())
    }

    /// Takes a while to return, so a test can act while an exchange is in flight.
    struct Slow {
        exchange: FakeExchange,
    }

    impl TokenExchange for Slow {
        async fn exchange(&self) -> Result<Jwt, AuthError> {
            let jwt = self.exchange.exchange().await;
            tokio::time::sleep(Duration::from_secs(5)).await;
            jwt
        }
    }

    /// Yields until `condition` holds. Used to wait for the refresh loop to update
    /// its state after an exchange.
    async fn until(condition: impl Fn() -> bool) {
        for _ in 0..100 {
            if condition() {
                return;
            }
            tokio::task::yield_now().await;
        }
        panic!("the condition did not hold");
    }

    #[tokio::test(start_paused = true)]
    async fn exchanges_once_and_serves_the_cached_jwt() {
        let fake = FakeExchange::minting(HOUR);
        let provider = provider(&fake);
        let token = provider.token().await.unwrap();
        assert_eq!(provider.token().await.unwrap(), token);
        assert_eq!(fake.exchanges(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_jwt_near_expiry_is_refreshed_on_demand() {
        // Live, but already inside the on-demand margin; its background refresh is
        // not due before the next call.
        let fake = FakeExchange::minting(Duration::from_secs(30));
        let provider = provider(&fake);
        let first = provider.token().await.unwrap();
        fake.mint(HOUR);

        let renewed = provider.token().await.unwrap();

        assert_ne!(renewed, first);
        assert_eq!(fake.exchanges(), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn concurrent_callers_share_one_exchange() {
        let fake = FakeExchange::minting(HOUR);
        let provider = provider(&fake);
        let callers: Vec<_> = (0..8)
            .map(|_| {
                let provider = provider.clone();
                tokio::spawn(async move { provider.token().await.unwrap() })
            })
            .collect();
        let mut tokens = Vec::new();
        for caller in callers {
            tokens.push(caller.await.unwrap());
        }
        assert!(tokens.iter().all(|token| token == &tokens[0]));
        assert_eq!(fake.exchanges(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn concurrent_callers_share_one_failed_exchange() {
        let fake = FakeExchange::default();
        fake.fail();
        let provider = provider(&fake);
        let callers: Vec<_> = (0..8)
            .map(|_| {
                let provider = provider.clone();
                tokio::spawn(async move { provider.token().await })
            })
            .collect();

        for caller in callers {
            let error = caller.await.unwrap().unwrap_err();
            assert!(!error.is_rejection(), "{error}");
        }
        assert_eq!(fake.exchanges(), 1);

        // A caller that comes after the failure asks the server itself.
        fake.mint(HOUR);
        provider.token().await.unwrap();
        assert_eq!(fake.exchanges(), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn a_rejected_credential_is_an_error_even_with_a_cached_jwt() {
        let fake = FakeExchange::minting(Duration::from_secs(30));
        let provider = provider(&fake);
        provider.token().await.unwrap();
        fake.reject();
        let error = provider.token().await.unwrap_err();
        assert!(error.is_rejection(), "{error}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_transient_failure_falls_back_to_the_live_jwt_only() {
        let fake = FakeExchange::minting(Duration::from_secs(30));
        let provider = provider(&fake);
        let live = provider.token().await.unwrap();
        fake.fail();
        assert_eq!(provider.token().await.unwrap(), live);
        tokio::time::advance(Duration::from_secs(30)).await;
        let error = provider.token().await.unwrap_err();
        assert!(!error.is_rejection(), "{error}");
    }

    #[tokio::test(start_paused = true)]
    async fn refreshes_in_the_background_halfway_through_the_lifetime() {
        let fake = FakeExchange::minting(HOUR);
        let provider = provider(&fake);
        let started = Instant::now();
        let first = provider.token().await.unwrap();
        fake.exchanged(2).await;
        let elapsed = started.elapsed().as_secs_f64();
        assert!((1620.0..=1981.0).contains(&elapsed), "{elapsed}");
        until(|| provider.token_is_not(&first)).await;
        assert_eq!(fake.exchanges(), 2);

        let refreshed = Instant::now();
        fake.exchanged(3).await;
        let elapsed = refreshed.elapsed().as_secs_f64();
        assert!((1620.0..=1981.0).contains(&elapsed), "{elapsed}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_failed_refresh_is_retried_after_the_failure_delay() {
        let fake = FakeExchange::minting(HOUR);
        let provider = provider(&fake);
        let token = provider.token().await.unwrap();
        fake.fail();
        fake.exchanged(2).await;
        let failed = Instant::now();
        fake.mint(HOUR);
        fake.exchanged(3).await;
        let waited = failed.elapsed();
        assert!(
            (RETRY_DELAY.mul_f64(0.75)..=RETRY_DELAY).contains(&waited),
            "{waited:?}"
        );
        until(|| provider.token_is_not(&token)).await;
        assert!(provider.refresh_loop_running());
    }

    #[tokio::test(start_paused = true)]
    async fn a_rejected_credential_near_expiry_stops_the_loop_until_on_demand_refresh() {
        // Too little runway for the loop to retry: on-demand refresh takes over.
        let fake = FakeExchange::minting(Duration::from_secs(30));
        let provider = provider(&fake);
        provider.token().await.unwrap();
        fake.reject();
        fake.exchanged(2).await;
        until(|| !provider.refresh_loop_running()).await;
        tokio::time::advance(RETRY_DELAY).await;
        assert_eq!(fake.exchanges(), 2);
        // Only an on-demand refresh exchanges again; its success starts a new loop.
        fake.mint(HOUR);
        provider.token().await.unwrap();
        assert_eq!(fake.exchanges(), 3);
        assert!(provider.refresh_loop_running());
    }

    #[tokio::test(start_paused = true)]
    async fn close_ends_the_loop_and_keeps_serving_the_cached_jwt() {
        let fake = FakeExchange::minting(HOUR);
        let provider = provider(&fake);
        let token = provider.token().await.unwrap();
        provider.close();
        assert!(!provider.refresh_loop_running());
        tokio::time::advance(HOUR - Duration::from_secs(120)).await;
        assert_eq!(provider.token().await.unwrap(), token);
        assert_eq!(fake.exchanges(), 1);
        // On-demand refresh still works after close; it starts no new loop.
        tokio::time::advance(Duration::from_secs(60)).await;
        assert_ne!(provider.token().await.unwrap(), token);
        assert!(!provider.refresh_loop_running());
    }

    #[tokio::test(start_paused = true)]
    async fn dropping_the_last_provider_ends_the_loop() {
        let fake = FakeExchange::minting(HOUR);
        let provider = provider(&fake);
        provider.token().await.unwrap();
        drop(provider);
        tokio::time::advance(2 * HOUR).await;
        assert_eq!(fake.exchanges(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn an_on_demand_refresh_shares_the_background_refresh_in_flight() {
        let fake = FakeExchange::minting(Duration::from_secs(100));
        let slow = Slow {
            exchange: fake.clone(),
        };
        let provider = JwtAuthProvider::new(slow, fake.state.clock, discard());
        let first = provider.token().await.unwrap();
        // The loop is now inside its exchange, halfway through the JWT's lifetime:
        // the cached JWT has under a minute left.
        fake.exchanged(2).await;
        assert_ne!(provider.token().await.unwrap(), first);
        assert_eq!(fake.exchanges(), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn a_background_refresh_in_flight_does_not_hold_up_callers() {
        let fake = FakeExchange::minting(HOUR);
        let provider = provider(&fake);
        let token = provider.token().await.unwrap();
        fake.stall();
        // The loop is now inside an exchange that never returns.
        fake.exchanged(2).await;
        let served = tokio::time::timeout(Duration::from_secs(1), provider.token()).await;
        assert_eq!(served.expect("waited on the refresh").unwrap(), token);
    }

    #[tokio::test(start_paused = true)]
    async fn replace_exchanges_once_per_rejected_jwt() {
        let fake = FakeExchange::minting(HOUR);
        let provider = provider(&fake);
        let first = provider.token().await.unwrap();
        let second = provider.replace(&first).await.unwrap();
        assert_ne!(second, first);
        // Already replaced: no exchange for the same rejection again, nor for a JWT
        // that is not the cached one.
        assert_eq!(provider.replace(&first).await.unwrap(), second);
        let other = Credential::from("someone else's".to_owned());
        assert_eq!(provider.replace(&other).await.unwrap(), second);
        assert_eq!(fake.exchanges(), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn a_rejected_jwt_is_not_served_again_when_replacing_it_fails() {
        let fake = FakeExchange::minting(HOUR);
        let provider = provider(&fake);
        let rejected = provider.token().await.unwrap();
        fake.fail();

        provider.replace(&rejected).await.unwrap_err();

        // It has an hour of runway, but the server refused it: `token` exchanges.
        provider.token().await.unwrap_err();
        fake.mint(HOUR);
        assert_ne!(provider.token().await.unwrap(), rejected);
    }

    /// Mints one JWT over and over, as a server whose JWTs for one caller differ
    /// only by the second they were issued in.
    struct Repeating {
        exchange: FakeExchange,
        jwt: Credential,
    }

    impl TokenExchange for Repeating {
        async fn exchange(&self) -> Result<Jwt, AuthError> {
            self.exchange.exchange().await?;
            Ok(Jwt::from(self.jwt.clone()))
        }
    }

    #[tokio::test(start_paused = true)]
    async fn concurrent_rejections_share_one_exchange_even_for_an_identical_replacement() {
        let fake = FakeExchange::default();
        let issued = fake.state.clock.now();
        let exchange = Repeating {
            exchange: fake.clone(),
            jwt: jwt(issued, issued + HOUR),
        };
        let provider = JwtAuthProvider::new(exchange, fake.state.clock, discard());
        let rejected = provider.token().await.unwrap();

        let callers: Vec<_> = (0..8)
            .map(|_| {
                let provider = provider.clone();
                let rejected = rejected.clone();
                tokio::spawn(async move { provider.replace(&rejected).await.unwrap() })
            })
            .collect();
        for caller in callers {
            caller.await.unwrap();
        }

        // One for `token`, one for the eight rejections.
        assert_eq!(fake.exchanges(), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn replacing_a_rejected_jwt_restarts_a_refresh_loop_that_had_stopped() {
        // Too little runway for the loop to retry a rejected credential: it stops.
        let fake = FakeExchange::minting(Duration::from_secs(30));
        let provider = provider(&fake);
        let first = provider.token().await.unwrap();
        fake.reject();
        fake.exchanged(2).await;
        until(|| !provider.refresh_loop_running()).await;
        fake.mint(HOUR);

        provider.replace(&first).await.unwrap();

        // The replacement is refreshed halfway through its lifetime with no caller
        // asking for a token.
        let replaced = Instant::now();
        let refreshed = tokio::time::timeout(HOUR, fake.exchanged(4)).await;
        assert!(
            refreshed.is_ok(),
            "no background refresh of the replacement"
        );
        let elapsed = replaced.elapsed().as_secs_f64();
        assert!((1620.0..=1981.0).contains(&elapsed), "{elapsed}");
    }

    impl<E: TokenExchange> JwtAuthProvider<E> {
        /// Whether the cached JWT is one other than `token`.
        fn token_is_not(&self, token: &Credential) -> bool {
            let cached = self.shared.cached_with_runway(Duration::ZERO);
            cached.is_some_and(|cached| &cached != token)
        }
    }
}
