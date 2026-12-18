//! The wire protocols. A new one is a module here implementing [`Wire`].

mod anthropic;
mod lmstudio;
mod openai;

use serde_json::Value;

use crate::{ChatRequest, Error, ModelInfo, ProviderKind, ReasoningLevel};

/// The protocol a provider speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Protocol {
    /// `POST /chat/completions`, `GET /models`.
    OpenAi,
    /// `POST /v1/messages`, `GET /v1/models`.
    Anthropic,
    /// The native LM Studio REST API: `POST /api/v1/chat`, `GET /api/v1/models`.
    LmStudio,
}

impl Protocol {
    pub(crate) fn wire(self) -> &'static dyn Wire {
        match self {
            Self::OpenAi => &openai::OpenAiWire,
            Self::Anthropic => &anthropic::AnthropicWire,
            Self::LmStudio => &lmstudio::LmStudioWire,
        }
    }
}

/// How an OpenAI compatible provider is told whether to reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Dialect {
    /// Reasons only when asked, so silence means no.
    WhenAsked,
    /// `reasoning_effort` in both directions.
    Effort,
    /// A `thinking` object beside the effort (DeepSeek).
    ThinkingObject,
    /// The boolean `enable_thinking` beside the effort (Qwen).
    EnableThinking,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Thinking {
    On,
    Off,
    Adaptive,
    /// Thinking with a fixed token budget, for models that predate adaptive thinking.
    Budget(u32),
    /// No thinking before the first answer, for models that refuse `Off`.
    BetweenTools,
}

/// One way of spelling the reasoning switch in a request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Variant {
    pub effort: Option<&'static str>,
    pub thinking: Option<Thinking>,
}

impl Variant {
    /// The request says nothing about reasoning.
    pub const SILENT: Variant = Variant {
        effort: None,
        thinking: None,
    };

    pub fn effort(effort: &'static str) -> Self {
        Self {
            effort: Some(effort),
            thinking: None,
        }
    }

    pub fn thinking(thinking: Thinking) -> Self {
        Self {
            effort: None,
            thinking: Some(thinking),
        }
    }
}

/// A piece of a server-sent event stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Delta {
    Text(String),
    Thinking,
    Failure(String),
}

/// Everything that differs between protocols.
pub(crate) trait Wire: Send + Sync {
    fn chat_url(&self, base: &str) -> String;

    fn models_url(&self, base: &str) -> String;

    fn headers(&self, kind: ProviderKind, api_key: &str) -> Vec<(&'static str, String)>;

    fn body(
        &self,
        kind: ProviderKind,
        request: &ChatRequest,
        variant: Variant,
        stream: bool,
        max_tokens: Option<u32>,
    ) -> Value;

    /// The answer of a request that was not streamed.
    fn answer(&self, body: &Value) -> Result<String, Error>;

    /// Reads the payload of one `data:` line.
    fn delta(&self, payload: &Value) -> Option<Delta>;

    fn models(&self, kind: ProviderKind, body: &Value) -> Vec<ModelInfo>;

    /// The spellings to try in order for a request at this level. The next one is tried
    /// when the service refuses the one before.
    fn reasoning_chain(
        &self,
        kind: ProviderKind,
        level: ReasoningLevel,
        model: Option<&ModelInfo>,
    ) -> Vec<Variant>;

    /// A smaller output limit to retry with, if the service refused the default one.
    fn smaller_output_limit(&self, _failure: &str) -> Option<u32> {
        None
    }
}

/// `base` without trailing slashes.
fn trimmed(base: &str) -> &str {
    base.trim().trim_end_matches('/')
}

fn bearer(api_key: &str) -> Option<(&'static str, String)> {
    let key = api_key.trim();
    (!key.is_empty()).then(|| ("Authorization", format!("Bearer {key}")))
}
