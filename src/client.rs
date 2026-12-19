//! Sending requests.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::StreamExt as _;
use serde_json::Value;

use crate::diagnosis::{from_status, shorten};
use crate::protocol::{Collected, Delta, Tuning, Variant, Wire};
use crate::{
    Answer, ChatRequest, Error, Image, ModelInfo, ProxyConfig, ReasoningLevel, ResponseFormat,
    Service, StreamEvent,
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

/// What a model has pushed a request to, so the next one starts there.
#[derive(Debug, Clone, Copy, Default)]
struct Refusal {
    /// How far down its chain of reasoning spellings.
    variant: usize,
    without_temperature: bool,
    completion_tokens: bool,
}

/// By address, model and level.
type Refusals = HashMap<(String, String, ReasoningLevel), Refusal>;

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

    /// Sends the request and returns the text of the answer. Pieces of a streamed answer
    /// are also passed to `on_event` as they arrive. A request with tools is better sent
    /// with [`AiClient::complete`]: here an answer of calls alone counts as empty.
    pub async fn chat(
        &self,
        connection: &Connection<'_>,
        request: &ChatRequest,
        on_event: impl FnMut(StreamEvent) + Send,
    ) -> Result<String, Error> {
        let answer = self.complete(connection, request, on_event).await?;
        if answer.text.is_empty() {
            Err(Error::Empty)
        } else {
            Ok(answer.text)
        }
    }

    /// Like [`AiClient::chat`], returning everything the model answered with.
    pub async fn complete(
        &self,
        connection: &Connection<'_>,
        request: &ChatRequest,
        mut on_event: impl FnMut(StreamEvent) + Send,
    ) -> Result<Answer, Error> {
        let mut exchange = self.exchange(*connection, self.timeouts.connect, self.timeouts.read)?;
        let service = connection.service;
        exchange.wire = service.kind().protocol().wire_for(request);
        let stream = request
            .stream
            .unwrap_or_else(|| service.can_model_stream(&request.model));
        let chain = self.chain(&exchange, request);
        let key = (
            exchange.wire.chat_url(&service.url),
            request.model.clone(),
            request.reasoning,
        );
        let refused = self
            .refusals
            .lock()
            .ok()
            .and_then(|refusals| refusals.get(&key).copied())
            .unwrap_or_default();
        let remember = |change: &dyn Fn(&mut Refusal)| {
            if let Ok(mut refusals) = self.refusals.lock() {
                change(refusals.entry(key.clone()).or_default());
            }
        };

        let mut tuning = Tuning {
            without_temperature: refused.without_temperature,
            completion_tokens: refused.completion_tokens,
            ..Tuning::default()
        };
        let mut index = refused.variant.min(chain.len() - 1);
        let outcome = loop {
            match exchange
                .send(request, chain[index], stream, &mut tuning, &mut on_event)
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
                    remember(&|refusal| refusal.variant = index);
                }
                outcome => break outcome,
            }
        };
        if tuning.without_temperature || tuning.completion_tokens {
            remember(&|refusal| {
                refusal.without_temperature = tuning.without_temperature;
                refusal.completion_tokens = tuning.completion_tokens;
            });
        }
        in_format(outcome?, &request.response_format)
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
                let mut tuning = Tuning::default();
                match exchange
                    .send(&request, *variant, streaming, &mut tuning, &mut |_| {})
                    .await
                {
                    Ok(answer) => {
                        return Ok(Probe {
                            reasoning,
                            streaming,
                            vision,
                            answer: answer.text,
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
        #[cfg(target_os = "android")]
        if !crate::android::is_initialized() && is_secure(&connection.service.url) {
            return Err(Error::NotInitialized);
        }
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

/// Whether the address needs certificate checks.
#[cfg(any(target_os = "android", test))]
fn is_secure(url: &str) -> bool {
    url.trim_start()
        .get(..6)
        .is_some_and(|scheme| scheme.eq_ignore_ascii_case("https:"))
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

    /// One request with one spelling of the reasoning switch, asked again for as long as
    /// the refusal names something `tuning` can give up.
    async fn send(
        &self,
        request: &ChatRequest,
        variant: Variant,
        stream: bool,
        tuning: &mut Tuning,
        on_event: &mut (impl FnMut(StreamEvent) + Send),
    ) -> Result<Answer, Error> {
        let kind = self.connection.service.kind();
        let url = self.wire.chat_url(&self.connection.service.url);
        let response = loop {
            let body = self.wire.body(kind, request, variant, stream, tuning);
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
            if matches!(status, 400 | 422) && tuning.adjust(self.wire, request, &body) {
                log::info!(
                    "the model {} refused a setting, asking again: {}",
                    request.model,
                    shorten(&body)
                );
                continue;
            }
            return Err(from_status(status, &body));
        };

        let mut collected = if stream {
            self.read_stream(response, on_event).await?
        } else {
            let body = response
                .text()
                .await
                .map_err(|error| self.transport_error(error))?;
            let parsed: Value =
                serde_json::from_str(&body).map_err(|_| Error::Service(shorten(&body)))?;
            self.wire.answer(&parsed)?
        };
        if let (Some(used), Some(limit)) = (collected.output_tokens, request.max_tokens) {
            collected.truncated |= used >= u64::from(limit);
        }
        if collected.text.trim().is_empty() {
            collected.text.clear();
        }
        let answer = self.wire.finish(kind, collected);
        if answer.text.is_empty() && answer.tool_calls.is_empty() {
            Err(Error::Empty)
        } else {
            Ok(answer)
        }
    }

    async fn read_stream(
        &self,
        response: reqwest::Response,
        on_event: &mut (impl FnMut(StreamEvent) + Send),
    ) -> Result<Collected, Error> {
        let mut collected = Collected::default();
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
                let answered = !collected.text.is_empty();
                match self.delta_of(&String::from_utf8_lossy(&line), &mut collected) {
                    Some(Delta::Text(piece)) => on_event(StreamEvent::Chunk(piece)),
                    Some(Delta::Thinking) if !answered && !thinking_reported => {
                        thinking_reported = true;
                        on_event(StreamEvent::Thinking);
                    }
                    Some(Delta::Failure(message)) => return Err(Error::Service(message)),
                    _ => {}
                }
            }
        }
        Ok(collected)
    }

    fn delta_of(&self, line: &str, collected: &mut Collected) -> Option<Delta> {
        let payload = line.strip_prefix("data:")?.trim();
        if payload.is_empty() || payload == "[DONE]" {
            return None;
        }
        self.wire
            .delta(&serde_json::from_str(payload).ok()?, collected)
    }
}

/// Holds an answer to the format asked for. Calls come with whatever text the model likes.
fn in_format(mut answer: Answer, format: &ResponseFormat) -> Result<Answer, Error> {
    if *format == ResponseFormat::Text || !answer.tool_calls.is_empty() {
        return Ok(answer);
    }
    let text = unfenced(&answer.text);
    let value: Option<Value> = serde_json::from_str(text).ok();
    let fits = value.is_some_and(|value| *format != ResponseFormat::Json || value.is_object());
    if !fits {
        return Err(Error::NotJson(shorten(&answer.text)));
    }
    answer.text = text.to_string();
    Ok(answer)
}

/// The text without the Markdown code fence models like to put around JSON.
fn unfenced(text: &str) -> &str {
    let text = text.trim();
    let inner = text
        .strip_prefix("```")
        .and_then(|rest| rest.strip_suffix("```"))
        // The rest of the opening line names a language.
        .and_then(|rest| rest.split_once('\n'))
        .map(|(_, body)| body.trim());
    inner.unwrap_or(text)
}

#[cfg(test)]
mod tests {
    use super::is_secure;

    #[test]
    fn only_https_addresses_need_certificate_checks() {
        assert!(is_secure("https://api.example.com/v1"));
        assert!(is_secure("  HTTPS://api.example.com"));
        assert!(!is_secure("http://192.0.2.1:1234"));
        assert!(!is_secure("https"));
        assert!(!is_secure(""));
    }
}
