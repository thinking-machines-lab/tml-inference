//! Duplex exchanges: a request whose body stays open while its response is read.

use std::fmt;
use std::io;
use std::pin::Pin;
use std::task::{Context, Poll};

use bytes::Bytes;
use futures_util::stream::{self, BoxStream};
use futures_util::{Stream, StreamExt, TryStreamExt};
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use reqwest::Method;
use tokio::sync::mpsc;

use super::{
    ApiError, HttpClient, InFlight, InvalidPath, PooledHttpClient, Request, RequestLine, Response,
};

/// A request that opens a duplex exchange, to a path under the client's base URL.
///
/// Its body stays open for the exchange's [`RequestBodySender`] to feed, unless the
/// request is given its [`whole_body`](OpenDuplexRequest::whole_body).
#[derive(Debug)]
pub struct OpenDuplexRequest {
    method: Method,
    /// The absolute path, starting with `/`, with any query string.
    path: String,
    headers: HeaderMap,
    body: RequestBody,
}

/// The body of a request that opens a duplex exchange.
#[derive(Debug)]
enum RequestBody {
    /// Stays open, with `initial` ahead of what the [`RequestBodySender`] sends.
    Open { initial: Option<Bytes> },
    /// Ends after these bytes.
    Whole(Bytes),
}

impl OpenDuplexRequest {
    /// Creates a request for `path`, which must start with `/`, for the reason
    /// [`Request::new`](super::Request::new) gives.
    pub fn new(method: Method, path: impl Into<String>) -> Result<Self, InvalidPath> {
        let path = path.into();
        if !path.starts_with('/') {
            return Err(InvalidPath { path });
        }
        Ok(Self {
            method,
            path,
            headers: HeaderMap::new(),
            body: RequestBody::Open { initial: None },
        })
    }

    pub fn header(mut self, name: HeaderName, value: HeaderValue) -> Self {
        self.headers.insert(name, value);
        self
    }

    /// Sets the first bytes of the open body. They go out with the request, so the
    /// server has them without waiting for the exchange to open.
    pub fn initial_body(mut self, initial_body: impl Into<Bytes>) -> Self {
        self.body = RequestBody::Open {
            initial: Some(initial_body.into()),
        };
        self
    }

    /// Sets the whole request body, which ends after these bytes instead of staying
    /// open. They go out with the request, so the server has a complete request
    /// without waiting for the exchange to open. Such an exchange has no
    /// [`RequestBodySender`].
    pub fn whole_body(mut self, whole_body: impl Into<Bytes>) -> Self {
        self.body = RequestBody::Whole(whole_body.into());
        self
    }
}

impl From<Request> for OpenDuplexRequest {
    /// A request that opens an exchange with the body of `request` as its whole body.
    fn from(request: Request) -> Self {
        Self {
            method: request.method,
            path: request.path,
            headers: request.headers,
            body: RequestBody::Whole(request.body.unwrap_or_default()),
        }
    }
}

/// Opens duplex exchanges as an [`HttpClient`], so that the clients that authenticate
/// and retry a request can wrap the request that opens an exchange.
pub struct DuplexHttpClient {
    http: PooledHttpClient,
}

impl DuplexHttpClient {
    pub fn new(http: PooledHttpClient) -> Self {
        Self { http }
    }
}

impl HttpClient for DuplexHttpClient {
    type Request = Request;
    type Response = DuplexExchange;
    type Error = ApiError;

    /// Opens an exchange as [`PooledHttpClient::open_duplex`] does, with the body of
    /// `request` as the whole request body: a wrapping client may send the request
    /// again, which a body that stays open does not allow.
    async fn send(&self, request: Request) -> Result<DuplexExchange, ApiError> {
        self.http.open_duplex(request.into()).await
    }
}

impl PooledHttpClient {
    /// Sends `request`, with a body that stays open unless the request has its whole
    /// body, and returns once the response's status and headers have arrived, which
    /// must happen within this client's timeout. From then on nothing bounds the
    /// exchange: it lasts until the caller drops either side of it, or the server ends
    /// the response.
    ///
    /// The exchange keeps a slot on a client of the pool until its response body is
    /// dropped. Over HTTP/2 it is one stream of that client's connection, which the
    /// client's other exchanges share. Over HTTP/1.1 it has a connection to itself,
    /// which closes with the exchange.
    ///
    /// A response with a non-2xx status is read in full, within the same timeout,
    /// and returned as [`ApiError::Status`].
    pub async fn open_duplex(
        &self,
        request: OpenDuplexRequest,
    ) -> Result<DuplexExchange, ApiError> {
        let OpenDuplexRequest {
            method,
            path,
            mut headers,
            body,
        } = request;
        for (name, value) in &self.headers {
            // A header the request sets itself takes precedence.
            headers.entry(name).or_insert_with(|| value.clone());
        }
        let line = RequestLine {
            method,
            base_url: self.pool.base_url.clone(),
            path,
        };
        let slot = self
            .pool
            .reserve()
            .map_err(|error| ApiError::no_response(line.clone(), &error))?;
        let (request_body, body) = match body {
            RequestBody::Open { initial } => {
                let (request_body, body) = request_body(initial);
                (Some(request_body), body)
            }
            RequestBody::Whole(whole) => (None, reqwest::Body::from(whole)),
        };
        let builder = slot
            .entry
            .client
            .request(line.method.clone(), line.url())
            .headers(headers)
            .body(body);
        // reqwest's own timeouts cover a response's body too, and this one stays open
        // for as long as the exchange does. So the wait is bounded here instead.
        let accepted = tokio::time::timeout(self.timeout, accepted_response(&line, builder));
        let Ok(accepted) = accepted.await else {
            return Err(ApiError::Timeout {
                message: format!("the server did not respond within {:?}", self.timeout),
                request: line,
            });
        };
        let response = accepted?;
        Ok(DuplexExchange {
            request_body,
            response_headers: response.headers().clone(),
            response_body: ResponseBody::new(line, response, slot),
        })
    }
}

/// Sends the request of `builder` and returns its response once the status and
/// headers have arrived, if the status is a success. Any other response is read in
/// full and returned as the error.
async fn accepted_response(
    line: &RequestLine,
    builder: reqwest::RequestBuilder,
) -> Result<reqwest::Response, ApiError> {
    let no_response = |error: reqwest::Error| ApiError::no_response(line.clone(), &error);
    let response = builder.send().await.map_err(no_response)?;
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let headers = response.headers().clone();
    // The caller still holds the request body's sender, which keeps the request
    // open. Dropping it before this read would abort the request, and could take
    // the rest of the response with it.
    let body = response.bytes().await.map_err(no_response)?;
    Err(ApiError::Status(Box::new(Response {
        request: line.clone(),
        status,
        headers,
        body,
    })))
}

/// Both directions of an open exchange.
///
/// The response body is what tells the caller that the server ended the exchange or
/// failed: the request body may keep taking bytes after the server stopped reading.
pub struct DuplexExchange {
    /// `None` for a request sent with its whole body, which has nothing more to take.
    pub request_body: Option<RequestBodySender>,
    /// The headers the server opened its response with.
    pub response_headers: HeaderMap,
    pub response_body: ResponseBody,
}

/// Feeds the body of an open request.
///
/// The body never ends cleanly: an exchange is over when its caller drops it, which
/// aborts the request, so the server never takes what it got for a complete request.
pub struct RequestBodySender {
    outgoing: mpsc::Sender<Bytes>,
}

impl RequestBodySender {
    /// Sends the next bytes of the request body; waits while the connection is not
    /// taking them.
    pub async fn send(&self, bytes: Bytes) -> Result<(), BodyClosed> {
        self.outgoing.send(bytes).await.map_err(|_| BodyClosed)
    }
}

/// The request body no longer takes bytes, because its exchange is over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BodyClosed;

impl fmt::Display for BodyClosed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("the request body is closed")
    }
}

impl std::error::Error for BodyClosed {}

/// A request body that starts with `first`, and the sender that feeds the rest.
fn request_body(first: Option<Bytes>) -> (RequestBodySender, reqwest::Body) {
    // Room for one item, so that the sender waits while the connection is not
    // taking the body.
    let (outgoing, receiver) = mpsc::channel(1);
    let chunks = stream::unfold(Some(receiver), |receiver| async {
        let mut receiver = receiver?;
        match receiver.recv().await {
            Some(bytes) => Some((Ok(bytes), Some(receiver))),
            // If the stream ended here, the body would end cleanly, and the server
            // would take what it got for the whole request. An error makes the
            // connection abort the request instead.
            None => Some((Err(sender_dropped()), None)),
        }
    });
    let first = stream::iter(first.map(Ok));
    let sender = RequestBodySender { outgoing };
    (sender, reqwest::Body::wrap_stream(first.chain(chunks)))
}

fn sender_dropped() -> io::Error {
    io::Error::other("the request body's sender was dropped")
}

/// The body of an open response: its bytes in the chunks the connection delivers,
/// which are not the chunks the server wrote. Ends when the server ends the
/// response, or after the first error.
pub struct ResponseBody {
    chunks: BoxStream<'static, Result<Bytes, ApiError>>,
    /// The exchange's slot on its client, released when the body is dropped.
    _slot: InFlight,
}

impl ResponseBody {
    /// The body of `response`, the response to the request of `line`, which holds
    /// `slot` on the client that sent it.
    fn new(line: RequestLine, response: reqwest::Response, slot: InFlight) -> Self {
        let chunks = response
            .bytes_stream()
            .map_err(move |error| ApiError::no_response(line.clone(), &error));
        Self {
            chunks: chunks.boxed(),
            _slot: slot,
        }
    }
}

impl Stream for ResponseBody {
    type Item = Result<Bytes, ApiError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.chunks.poll_next_unpin(cx)
    }
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;
    use std::time::Duration;

    use axum::body::Body;
    use axum::extract::State;
    use axum::http::StatusCode as AxumStatus;
    use axum::routing::post;
    use axum::Router;
    use reqwest::{Method, StatusCode, Url};

    use super::super::{ClientConnectionPoolType, ClientConnectionRegistry, HttpClientConfig};
    use super::*;

    /// How the server saw a request body end.
    #[derive(Debug, PartialEq, Eq)]
    enum RequestEnd {
        Finished,
        Aborted,
    }

    /// A server on a free port, and how the request body of each `/echo` ended.
    async fn serve() -> (String, mpsc::UnboundedReceiver<RequestEnd>) {
        let (request_ends, request_ended) = mpsc::unbounded_channel();
        let app = Router::new()
            .route("/echo", post(echo))
            .route("/echo_whole", post(echo_whole))
            .route("/refuse", post(refuse))
            .with_state(request_ends);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (base_url, request_ended)
    }

    /// Responds with each chunk of the request body as it arrives, and ends the
    /// response when the request body ends.
    async fn echo(
        State(request_ends): State<mpsc::UnboundedSender<RequestEnd>>,
        request_body: Body,
    ) -> Body {
        let (echo, echoes) = mpsc::unbounded_channel();
        // The request body is read by a task of its own, so that its end is seen
        // even if the connection stops asking for the response.
        tokio::spawn(async move {
            let mut chunks = request_body.into_data_stream();
            let end = loop {
                match chunks.next().await {
                    Some(Ok(chunk)) => {
                        let _ = echo.send(chunk);
                    }
                    Some(Err(_)) => break RequestEnd::Aborted,
                    None => break RequestEnd::Finished,
                }
            };
            let _ = request_ends.send(end);
        });
        Body::from_stream(stream::unfold(echoes, |mut echoes| async {
            let chunk = echoes.recv().await?;
            Some((Ok::<_, Infallible>(chunk), echoes))
        }))
    }

    /// Answers once it has the whole request body: responds with it, and leaves the
    /// response open.
    async fn echo_whole(request_body: Bytes) -> Body {
        let echo = stream::once(async { Ok::<_, Infallible>(request_body) });
        Body::from_stream(echo.chain(stream::pending()))
    }

    /// Refuses the request without reading its body.
    async fn refuse() -> (AxumStatus, &'static str) {
        (AxumStatus::FORBIDDEN, "not allowed")
    }

    fn client(base_url: &str) -> PooledHttpClient {
        ClientConnectionRegistry::new(Duration::from_secs(5)).get(HttpClientConfig {
            base_url: Url::parse(base_url).unwrap(),
            pool_type: ClientConnectionPoolType::Stream,
            headers: HeaderMap::new(),
            timeout: Duration::from_secs(5),
        })
    }

    /// An open exchange with the server's `/echo`.
    async fn open_echo(base_url: &str) -> DuplexExchange {
        match client(base_url).open_duplex(post_to("/echo")).await {
            Ok(exchange) => exchange,
            Err(error) => panic!("the exchange did not open: {error}"),
        }
    }

    fn post_to(path: &str) -> OpenDuplexRequest {
        OpenDuplexRequest::new(Method::POST, path).unwrap()
    }

    /// Generation depends on the exchange being duplex: the server answers each
    /// message while the request body is still open. A client that sent its whole
    /// body before it read the response would wait here forever.
    #[tokio::test]
    async fn the_response_is_read_while_the_request_body_is_open() {
        let (base_url, _) = serve().await;
        let DuplexExchange {
            request_body,
            mut response_body,
            ..
        } = open_echo(&base_url).await;
        let request_body = request_body.expect("the request body is open");

        for message in [&b"one"[..], &b"two"[..]] {
            request_body
                .send(Bytes::from_static(message))
                .await
                .unwrap();
            let echoed = response_body.next().await.unwrap().unwrap();
            assert_eq!(&echoed[..], message);
        }
    }

    /// A server, or a proxy on the way to it, may answer only once it has the whole
    /// request. A request sent with its whole body must be complete without its
    /// caller waiting for that answer, and its response must still reach the caller
    /// while it is open.
    #[tokio::test]
    async fn a_request_with_its_whole_body_is_complete_before_the_server_answers() {
        let (base_url, _) = serve().await;
        let request = post_to("/echo_whole").whole_body(Bytes::from_static(b"one"));

        let mut exchange = match client(&base_url).open_duplex(request).await {
            Ok(exchange) => exchange,
            Err(error) => panic!("the exchange did not open: {error}"),
        };

        let echoed = exchange.response_body.next().await.unwrap().unwrap();
        assert_eq!(&echoed[..], b"one");
    }

    /// The clients that authenticate and retry a request only reach the server
    /// through an [`HttpClient`], so the request that opens an exchange must be
    /// sendable through one, with its method, headers and body.
    #[tokio::test]
    async fn an_exchange_opens_through_the_duplex_client_with_the_requests_whole_body() {
        let (base_url, _) = serve().await;
        let request = Request::new(Method::POST, "/echo_whole")
            .unwrap()
            .body("one");

        let opened = DuplexHttpClient::new(client(&base_url)).send(request).await;

        let mut exchange = match opened {
            Ok(exchange) => exchange,
            Err(error) => panic!("the exchange did not open: {error}"),
        };
        let echoed = exchange.response_body.next().await.unwrap().unwrap();
        assert_eq!(&echoed[..], b"one");
    }

    /// Dropping the exchange is how a caller ends it. If the server saw that as the
    /// end of a complete request, it would take a cut-off message for a whole one.
    #[tokio::test]
    async fn dropping_the_exchange_aborts_the_request() {
        let (base_url, mut request_ended) = serve().await;
        let exchange = open_echo(&base_url).await;
        let DuplexExchange {
            request_body,
            mut response_body,
            ..
        } = exchange;
        let request_body = request_body.expect("the request body is open");
        // The echo shows that the server is reading the body.
        request_body.send(Bytes::from_static(b"one")).await.unwrap();
        response_body.next().await.unwrap().unwrap();

        drop(request_body);
        drop(response_body);

        assert_eq!(request_ended.recv().await, Some(RequestEnd::Aborted));
    }

    /// A request the server refuses, such as one with a bad credential, must reach
    /// the caller as the status and body that say why, not as an open exchange.
    #[tokio::test]
    async fn a_status_other_than_success_is_an_error() {
        let (base_url, _) = serve().await;
        let Err(error) = client(&base_url).open_duplex(post_to("/refuse")).await else {
            panic!("the exchange opened");
        };
        let ApiError::Status(response) = error else {
            panic!("not a status error: {error}");
        };
        assert_eq!(response.status, StatusCode::FORBIDDEN);
        assert_eq!(&response.body[..], b"not allowed");
    }
}
