//! The wire protocols. A new one is a module here implementing [`Wire`].

mod anthropic;
mod lmstudio;
mod openai;

use std::collections::BTreeMap;

use serde_json::Value;

use crate::{
    Answer, ChatRequest, Error, ModelInfo, Opaque, ProviderKind, ReasoningLevel, ResponseFormat,
    ToolCall, ToolChoice,
};

/// The protocol a provider speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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

    /// The wire for one request. LM Studio's own API has neither tools nor response
    /// formats, so such requests go to its OpenAI compatible endpoint.
    pub(crate) fn wire_for(self, request: &ChatRequest) -> &'static dyn Wire {
        match self {
            Self::LmStudio if request.is_structured() => &lmstudio::LmStudioCompatWire,
            _ => self.wire(),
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

/// What a piece of a server-sent event stream means for the caller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Delta {
    Text(String),
    Thinking,
    Failure(String),
}

/// An answer as it is put together, from one body or from the events of a stream.
#[derive(Debug, Default)]
pub(crate) struct Collected {
    pub text: String,
    /// OpenAI: the calls by their index.
    pub calls: Vec<PendingCall>,
    /// Anthropic: the content blocks by their index, with the input still being written.
    pub blocks: BTreeMap<u64, (Value, String)>,
    /// OpenAI: the thinking, where a service wants it back.
    pub reasoning: String,
    pub truncated: bool,
    /// LM Studio: the only sign of a truncated answer.
    pub output_tokens: Option<u64>,
}

#[derive(Debug, Default)]
pub(crate) struct PendingCall {
    pub index: u64,
    pub id: String,
    pub name: String,
    pub arguments: String,
    pub extra: Option<Value>,
}

impl PendingCall {
    pub fn finish(self, position: usize) -> ToolCall {
        ToolCall {
            id: if self.id.is_empty() {
                format!("call_{position}")
            } else {
                self.id
            },
            name: self.name,
            arguments: parse_arguments(&self.arguments),
            extra: self.extra,
        }
    }
}

/// Keeps what is not JSON as a string, so that the caller sees what the model wrote.
pub(crate) fn parse_arguments(arguments: &str) -> Value {
    if arguments.trim().is_empty() {
        return Value::Object(Default::default());
    }
    serde_json::from_str(arguments).unwrap_or_else(|_| Value::String(arguments.to_string()))
}

/// The settings given up or respelled because a service refused them. Each step is taken
/// once, so asking again always ends.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Tuning {
    pub without_temperature: bool,
    /// `max_completion_tokens` instead of `max_tokens`.
    pub completion_tokens: bool,
    /// An output limit for a request that set none.
    pub limit: Option<u32>,
    /// How far the response format has been weakened: see [`Tuning::JSON_IN_WORDS`].
    pub json: u8,
    /// How a forced tool call is asked for: natively, by offering only that tool, or in
    /// words.
    pub choice: u8,
}

impl Tuning {
    /// No format parameter at all, the instruction alone.
    pub const JSON_IN_WORDS: u8 = 2;
    pub const CHOICE_ONLY_TOOL: u8 = 1;
    pub const CHOICE_IN_WORDS: u8 = 2;

    /// The next step for this refusal, if the request has anything left to give up.
    pub fn adjust(&mut self, wire: &dyn Wire, request: &ChatRequest, failure: &str) -> bool {
        let lower = failure.to_lowercase();
        let mentions = |words: &[&str]| words.iter().any(|word| lower.contains(word));
        // A value out of range is the caller's mistake and is reported.
        if request.temperature.is_some()
            && !self.without_temperature
            && mentions(&["temperature"])
            && mentions(&["support", "deprecated", "may only", "not permitted"])
        {
            self.without_temperature = true;
            return true;
        }
        if request.max_tokens.is_some()
            && !self.completion_tokens
            && mentions(&["max_completion_tokens"])
        {
            self.completion_tokens = true;
            return true;
        }
        if request.max_tokens.is_none() && self.limit.is_none() {
            if let Some(limit) = wire.smaller_output_limit(failure) {
                self.limit = Some(limit);
                return true;
            }
        }
        if !request.tools.is_empty() && mentions(&["tool_choice", "forces tool use"]) {
            let next = match (&request.tool_choice, self.choice) {
                (ToolChoice::Named(_), 0) => Self::CHOICE_ONLY_TOOL,
                (ToolChoice::Named(_), Self::CHOICE_ONLY_TOOL) | (ToolChoice::Required, 0) => {
                    Self::CHOICE_IN_WORDS
                }
                _ => return false,
            };
            self.choice = next;
            return true;
        }
        if request.response_format != ResponseFormat::Text
            && self.json < Self::JSON_IN_WORDS
            && mentions(&[
                "response_format",
                "response format",
                "json_schema",
                "json_object",
                "json mode",
                "output_config.format",
                "output_format",
                "structured output",
            ])
        {
            self.json += 1;
            return true;
        }
        false
    }

    /// The system prompt with what has to be said in words.
    pub fn system(&self, request: &ChatRequest) -> Option<String> {
        let mut parts: Vec<String> = request.system.iter().cloned().collect();
        // Said even beside a format parameter: some services insist on the word "JSON".
        match &request.response_format {
            ResponseFormat::Text => {}
            ResponseFormat::Json => parts.push(
                "Answer with a single JSON object and nothing else: no code fences and no \
                 commentary."
                    .into(),
            ),
            ResponseFormat::JsonSchema { schema, .. } => parts.push(format!(
                "Answer with a single JSON value and nothing else: no code fences and no \
                 commentary. It must follow this JSON Schema: {schema}"
            )),
        }
        if self.choice == Self::CHOICE_IN_WORDS {
            match &request.tool_choice {
                ToolChoice::Named(name) => {
                    parts.push(format!("Answer by calling the tool \"{name}\"."))
                }
                ToolChoice::Required => parts.push("Answer by calling one of the tools.".into()),
                _ => {}
            }
        }
        (!parts.is_empty()).then(|| parts.join("\n\n"))
    }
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
        tuning: &Tuning,
    ) -> Value;

    /// Reads an answer that was not streamed.
    fn answer(&self, body: &Value) -> Result<Collected, Error>;

    /// Reads the payload of one `data:` line.
    fn delta(&self, payload: &Value, collected: &mut Collected) -> Option<Delta>;

    /// The finished answer of what was collected.
    fn finish(&self, kind: ProviderKind, collected: Collected) -> Answer;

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

/// An answer without anything to send back.
fn answer_of(text: String, tool_calls: Vec<ToolCall>, truncated: bool) -> Answer {
    Answer {
        text,
        tool_calls,
        truncated,
        opaque: None,
    }
}

fn opaque(protocol: Protocol, data: Value) -> Option<Opaque> {
    Some(Opaque { protocol, data })
}

/// `base` without trailing slashes.
fn trimmed(base: &str) -> &str {
    base.trim().trim_end_matches('/')
}

fn bearer(api_key: &str) -> Option<(&'static str, String)> {
    let key = api_key.trim();
    (!key.is_empty()).then(|| ("Authorization", format!("Bearer {key}")))
}
