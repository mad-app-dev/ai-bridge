//! Sending requests.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::StreamExt as _;
use serde_json::Value;

use crate::diagnosis::{from_status, shorten};
use crate::protocol::{Delta, Variant, Wire};
use crate::{
    ChatRequest, Error, Image, ModelInfo, ProxyConfig, ReasoningLevel, Service, StreamEvent,
};

const PROBE_PROMPT: &str = "Reply with the single word OK and nothing else.";
const PROBE_IMAGE_PROMPT: &str = "Read the text in this image and reply with it and nothing else.";
const PROBE_LEVEL: ReasoningLevel = ReasoningLevel::Medium;
/// Whether to stream and whether to ask for reasoning, the most capable combination first.
const PROBE_ATTEMPTS: [(bool, bool); 4] =
    [(true, true), (true, false), (false, true), (false, false)];

/// Where and how to reach one service.
#[derive(Debug, Clone, Copy)]
pub struct Connection<'a> {
    pub service: &'a Service,
    /// The plain key, empty when the service needs none.
    pub api_key: &'a str,
    /// `None` connects directly, ignoring the system's proxy settings.
    pub proxy: Option<&'a ProxyConfig>,
}

impl<'a> Connection<'a> {
    pub fn new(service: &'a Service) -> Self {
        Self {
            service,
            api_key: "",
            proxy: None,
        }
    }

    pub fn with_key(mut self, api_key: &'a str) -> Self {
        self.api_key = api_key;
        self
    }

    pub fn with_proxy(mut self, proxy: Option<&'a ProxyConfig>) -> Self {
        self.proxy = proxy;
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timeouts {
    pub connect: Duration,
    /// The longest silence tolerated while waiting for an answer.
    pub read: Duration,
    pub models_connect: Duration,
    pub models_read: Duration,
}

impl Default for Timeouts {
    fn default() -> Self {
        Self {
            connect: Duration::from_secs(20),
            read: Duration::from_secs(180),
            models_connect: Duration::from_secs(15),
            models_read: Duration::from_secs(45),
        }
    }
}

/// What a test request proved about a model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Probe {
    pub reasoning: bool,
    pub streaming: bool,
    pub vision: bool,
    pub answer: String,
}

/// How far down its chain a model has pushed a request, so the next one starts there.
type Refusals = HashMap<(String, String, ReasoningLevel), usize>;

/// The client. Cloning is cheap and clones share what was learnt about models.
#[derive(Debug, Clone, Default)]
pub struct AiClient {
    timeouts: Timeouts,
    refusals: Arc<Mutex<Refusals>>,
}

struct Exchange<'a> {
    connection: Connection<'a>,
    http: reqwest::Client,
    wire: &'static dyn Wire,
}

impl AiClient {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_timeouts(timeouts: Timeouts) -> Self {
        Self {
            timeouts,
            ..Self::default()
        }
    }

    /// Sends the request and returns the whole answer. Pieces of a streamed answer are
    /// also passed to `on_event` as they arrive.
    pub async fn chat(
        &self,
        connection: &Connection<'_>,
        request: &ChatRequest,
        mut on_event: impl FnMut(StreamEvent) + Send,
    ) -> Result<String, Error> {
        let exchange = self.exchange(*connection, self.timeouts.connect, self.timeouts.read)?;
        let service = connection.service;
        let stream = request
            .stream
            .unwrap_or_else(|| service.can_model_stream(&request.model));
        let chain = self.chain(&exchange, request);
        let key = (
            exchange.wire.chat_url(&service.url),
            request.model.clone(),
            request.reasoning,
        );
        let start = self
            .refusals
            .lock()
            .map(|refusals| refusals.get(&key).copied().unwrap_or(0))
            .unwrap_or(0)
            .min(chain.len() - 1);

        let mut index = start;
        loop {
            match exchange
                .send(request, chain[index], stream, &mut on_event)
                .await
            {
                Err(Error::NoReasoning(reason)) if index + 1 < chain.len() => {
                    log::info!(
                        "the model {} refused {:?}, asking again with {:?}: {reason}",
                        request.model,
                        chain[index],
                        chain[index + 1]
                    );
                    index += 1;
                    if let Ok(mut refusals) = self.refusals.lock() {
                        refusals.insert(key.clone(), index);
                    }
                }
                outcome => return outcome,
            }
        }
    }

    /// The spellings of the reasoning switch for this request, never empty.
    fn chain(&self, exchange: &Exchange<'_>, request: &ChatRequest) -> Vec<Variant> {
        let service = exchange.connection.service;
        // A model known not to reason is told nothing in either direction.
        if !service.may_model_reason(&request.model) {
            if request.reasoning != ReasoningLevel::None {
                log::info!("the model {} cannot reason", request.model);
            }
            return vec![Variant::SILENT];
        }
        let chain = exchange.wire.reasoning_chain(
            service.kind(),
            request.reasoning,
            service.find_model(&request.model),
        );
        if chain.is_empty() {
            vec![Variant::SILENT]
        } else {
            chain
        }
    }

    /// The models the service offers. An empty list is an error.
    pub async fn list_models(&self, connection: &Connection<'_>) -> Result<Vec<ModelInfo>, Error> {
        let timeouts = self.timeouts;
        let exchange = self.exchange(*connection, timeouts.models_connect, timeouts.models_read)?;
        let kind = connection.service.kind();
        let url = exchange.wire.models_url(&connection.service.url);
        let response = exchange
            .prepare(exchange.http.get(url))
            .send()
            .await
            .map_err(|error| exchange.transport_error(error))?;
        let status = response.status().as_u16();
        let body = response
            .text()
            .await
            .map_err(|error| exchange.transport_error(error))?;
        if status >= 400 {
            log::warn!(
                "the model list failed with HTTP {status}: {}",
                shorten(&body)
            );
            return Err(from_status(status, &body));
        }
        let models = serde_json::from_str::<Value>(&body)
            .map(|body| exchange.wire.models(kind, &body))
            .unwrap_or_default();
        if models.is_empty() {
            log::warn!("the model list came back empty: {}", shorten(&body));
            return Err(Error::Empty);
        }
        Ok(models)
    }

    /// Asks the model itself what it can do, giving up one capability at a time.
    pub async fn probe(
        &self,
        connection: &Connection<'_>,
        model: &str,
        picture: Option<Image>,
    ) -> Result<Probe, Error> {
        let exchange = self.exchange(*connection, self.timeouts.connect, self.timeouts.read)?;
        let mut request = ChatRequest::user(
            model,
            if picture.is_some() {
                PROBE_IMAGE_PROMPT
            } else {
                PROBE_PROMPT
            },
        );
        let vision = picture.is_some();
        if let Some(picture) = picture {
            request = request.with_image(picture);
        }
        let service = connection.service;
        let asking =
            exchange
                .wire
                .reasoning_chain(service.kind(), PROBE_LEVEL, service.find_model(model));

        let mut failure = Error::Empty;
        for (streaming, reasoning) in PROBE_ATTEMPTS {
            let variants: &[Variant] = if reasoning {
                &asking
            } else {
                &[Variant::SILENT]
            };
            for variant in variants {
                match exchange
                    .send(&request, *variant, streaming, &mut |_| {})
                    .await
                {
                    Ok(answer) => {
                        return Ok(Probe {
                            reasoning,
                            streaming,
                            vision,
                            answer,
                        })
                    }
                    // Only an objection to the request is worth another spelling: a bad
                    // key or a dead proxy would fail the same way every time.
                    Err(error @ (Error::NoReasoning(_) | Error::Service(_) | Error::Empty)) => {
                        log::info!("the test of {model} failed: {error}");
                        failure = error;
                    }
                    Err(error) => return Err(error),
                }
            }
        }
        Err(failure)
    }

    fn exchange<'a>(
        &self,
        connection: Connection<'a>,
        connect: Duration,
        read: Duration,
    ) -> Result<Exchange<'a>, Error> {
        let mut builder = reqwest::Client::builder()
            .connect_timeout(connect)
            .read_timeout(read)
            // A pooled connection would outlive a change of the proxy settings.
            .pool_max_idle_per_host(0);
        builder = match connection.proxy {
            Some(proxy) => builder.proxy(
                reqwest::Proxy::all(proxy.url())
                    .map_err(|error| Error::Proxy(error.to_string()))?,
            ),
            None => builder.no_proxy(),
        };
        Ok(Exchange {
            connection,
            http: builder
                .build()
                .map_err(|error| Error::Service(error.to_string()))?,
            wire: connection.service.kind().protocol().wire(),
        })
    }
}

impl Exchange<'_> {
    fn prepare(&self, mut request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        request = request.header("Accept", "application/json");
        let kind = self.connection.service.kind();
        for (name, value) in self.wire.headers(kind, self.connection.api_key) {
            request = request.header(name, value);
        }
        request
    }

    fn transport_error(&self, error: reqwest::Error) -> Error {
        let error = error.without_url();
        if error.is_timeout() {
            return Error::Timeout;
        }
        let mut text = error.to_string();
        let mut source = std::error::Error::source(&error);
        while let Some(cause) = source {
            text = format!("{text}: {cause}");
            source = cause.source();
        }
        let proxied = self.connection.proxy.is_some();
        if proxied && (error.is_connect() || text.to_lowercase().contains("socks")) {
            Error::Proxy(shorten(&text))
        } else if error.is_connect() || error.is_builder() {
            Error::Unreachable(shorten(&text))
        } else {
            Error::Service(shorten(&text))
        }
    }

    /// One request with one spelling of the reasoning switch.
    async fn send(
        &self,
        request: &ChatRequest,
        variant: Variant,
        stream: bool,
        on_event: &mut (impl FnMut(StreamEvent) + Send),
    ) -> Result<String, Error> {
        let kind = self.connection.service.kind();
        let url = self.wire.chat_url(&self.connection.service.url);
        let mut limit = None;
        let response = loop {
            let body = self.wire.body(kind, request, variant, stream, limit);
            let response = self
                .prepare(self.http.post(&url))
                .json(&body)
                .send()
                .await
                .map_err(|error| self.transport_error(error))?;
            let status = response.status().as_u16();
            if status < 400 {
                break response;
            }
            let body = response
                .text()
                .await
                .map_err(|error| self.transport_error(error))?;
            match self.wire.smaller_output_limit(&body) {
                Some(smaller) if limit.is_none() && status == 400 => limit = Some(smaller),
                _ => return Err(from_status(status, &body)),
            }
        };

        if !stream {
            let body = response
                .text()
                .await
                .map_err(|error| self.transport_error(error))?;
            let parsed: Value =
                serde_json::from_str(&body).map_err(|_| Error::Service(shorten(&body)))?;
            return self.wire.answer(&parsed);
        }

        let mut answer = String::new();
        let mut thinking_reported = false;
        let mut pending: Vec<u8> = Vec::new();
        let mut chunks = response.bytes_stream();
        let mut open = true;
        while open {
            match chunks.next().await {
                Some(chunk) => {
                    pending.extend_from_slice(&chunk.map_err(|error| self.transport_error(error))?)
                }
                None => {
                    // The last line may arrive without its newline.
                    open = false;
                    pending.push(b'\n');
                }
            }
            while let Some(end) = pending.iter().position(|&byte| byte == b'\n') {
                let line: Vec<u8> = pending.drain(..=end).collect();
                match self.delta_of(&String::from_utf8_lossy(&line)) {
                    Some(Delta::Text(piece)) => {
                        answer.push_str(&piece);
                        on_event(StreamEvent::Chunk(piece));
                    }
                    Some(Delta::Thinking) if answer.is_empty() && !thinking_reported => {
                        thinking_reported = true;
                        on_event(StreamEvent::Thinking);
                    }
                    Some(Delta::Failure(message)) => return Err(Error::Service(message)),
                    _ => {}
                }
            }
        }
        if answer.is_empty() {
            Err(Error::Empty)
        } else {
            Ok(answer)
        }
    }

    fn delta_of(&self, line: &str) -> Option<Delta> {
        let payload = line.strip_prefix("data:")?.trim();
        if payload.is_empty() || payload == "[DONE]" {
            return None;
        }
        self.wire.delta(&serde_json::from_str(payload).ok()?)
    }
}
