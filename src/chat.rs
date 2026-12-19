//! A protocol independent chat request.

use base64::Engine as _;
use serde_json::Value;

use crate::{Protocol, ReasoningLevel};

/// A picture to show the model.
#[derive(Clone, PartialEq, Eq)]
pub struct Image {
    pub mime: String,
    pub data: Vec<u8>,
}

impl Image {
    pub fn png(data: Vec<u8>) -> Self {
        Self {
            mime: "image/png".into(),
            data,
        }
    }

    /// The word "test" in black on white, for checking that a model can be shown a picture.
    pub fn probe() -> Self {
        Self::png(include_bytes!("../assets/probe-test.png").to_vec())
    }

    pub(crate) fn base64(&self) -> String {
        base64::engine::general_purpose::STANDARD.encode(&self.data)
    }

    pub fn data_url(&self) -> String {
        format!("data:{};base64,{}", self.mime, self.base64())
    }
}

impl std::fmt::Debug for Image {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Image({}, {} bytes)", self.mime, self.data.len())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Part {
    Text(String),
    Image(Image),
    /// A call the model asked for, in an assistant message.
    ToolCall(ToolCall),
    /// What a call returned, in a user message.
    ToolResult(ToolResult),
    /// What a service wants sent back with an assistant turn, such as signed thinking.
    Opaque(Opaque),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    pub role: Role,
    pub parts: Vec<Part>,
}

/// A part of an assistant turn that only the service which sent it can read. It is built by
/// [`Answer::message`] and left out of requests in another protocol.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Opaque {
    pub(crate) protocol: Protocol,
    pub(crate) data: Value,
}

/// A function the model may ask to be run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tool {
    pub name: String,
    /// What it does and when to use it; the model decides from this.
    pub description: String,
    /// The arguments as a JSON Schema of an object.
    pub parameters: Value,
}

impl Tool {
    pub fn new(name: impl Into<String>, description: impl Into<String>, parameters: Value) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }
}

/// Whether the model has to call a tool. Models that refuse to be forced are asked in
/// words instead, so check [`Answer::tool_calls`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ToolChoice {
    /// The model decides.
    #[default]
    Auto,
    /// The tools are described, but none may be called.
    None,
    /// At least one of the tools.
    Required,
    /// This tool.
    Named(String),
}

/// A call the model asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ToolCall {
    /// Ties the result to the call.
    pub id: String,
    pub name: String,
    /// Normally an object. A string holds what the model wrote when it was not valid JSON.
    pub arguments: Value,
    /// Sent back with the call as it came (Gemini signs its calls this way).
    pub(crate) extra: Option<Value>,
}

impl ToolCall {
    /// For restoring a conversation the application has stored.
    pub fn new(id: impl Into<String>, name: impl Into<String>, arguments: Value) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            arguments,
            extra: None,
        }
    }

    pub fn result(&self, content: impl Into<String>) -> ToolResult {
        ToolResult {
            call_id: self.id.clone(),
            content: content.into(),
            is_error: false,
        }
    }

    /// The call failed; the content says how, and the model can react to it.
    pub fn failure(&self, content: impl Into<String>) -> ToolResult {
        ToolResult {
            is_error: true,
            ..self.result(content)
        }
    }
}

/// What a tool returned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolResult {
    pub call_id: String,
    pub content: String,
    pub is_error: bool,
}

/// The shape the answer has to take.
///
/// In the JSON formats a successful answer is guaranteed to be valid JSON: the service is
/// told in the strictest way it accepts, code fences are stripped, and anything else is
/// [`crate::Error::NotJson`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResponseFormat {
    #[default]
    Text,
    /// A JSON object.
    Json,
    /// JSON following a schema. Services without schema support are given it in words, so
    /// the result is checked to be JSON but not against the schema.
    JsonSchema { name: String, schema: Value },
}

/// The whole answer of a model.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Answer {
    /// Empty when the model only called tools.
    pub text: String,
    pub tool_calls: Vec<ToolCall>,
    /// The answer stopped at the output limit.
    pub truncated: bool,
    pub(crate) opaque: Option<Opaque>,
}

impl Answer {
    /// This turn as a message, for continuing the conversation.
    pub fn message(&self) -> Message {
        let text = Some(&self.text)
            .filter(|text| !text.is_empty())
            .map(|text| Part::Text(text.clone()));
        Message {
            role: Role::Assistant,
            parts: self
                .opaque
                .iter()
                .map(|opaque| Part::Opaque(opaque.clone()))
                .chain(text)
                .chain(self.tool_calls.iter().cloned().map(Part::ToolCall))
                .collect(),
        }
    }
}

/// What to ask a model.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ChatRequest {
    pub model: String,
    pub system: Option<String>,
    pub messages: Vec<Message>,
    pub reasoning: ReasoningLevel,
    /// `None` streams whenever the model is able to.
    pub stream: Option<bool>,
    /// `None` leaves the service's default. A model that refuses the setting is asked
    /// again without it.
    pub temperature: Option<f32>,
    /// The most tokens the answer may take, thinking included. `None` leaves the service's
    /// default.
    pub max_tokens: Option<u32>,
    pub response_format: ResponseFormat,
    pub tools: Vec<Tool>,
    pub tool_choice: ToolChoice,
}

impl ChatRequest {
    /// A single message from the user.
    pub fn user(model: impl Into<String>, prompt: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            system: None,
            messages: vec![Message {
                role: Role::User,
                parts: vec![Part::Text(prompt.into())],
            }],
            reasoning: ReasoningLevel::None,
            stream: None,
            temperature: None,
            max_tokens: None,
            response_format: ResponseFormat::Text,
            tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
        }
    }

    /// Adds a picture to the last message.
    pub fn with_image(mut self, image: Image) -> Self {
        if let Some(message) = self.messages.last_mut() {
            message.parts.push(Part::Image(image));
        }
        self
    }

    pub fn with_reasoning(mut self, level: ReasoningLevel) -> Self {
        self.reasoning = level;
        self
    }

    pub fn with_system(mut self, system: impl Into<String>) -> Self {
        self.system = Some(system.into());
        self
    }

    pub fn with_stream(mut self, stream: bool) -> Self {
        self.stream = Some(stream);
        self
    }

    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Asks for a JSON object and nothing else.
    pub fn with_json(mut self) -> Self {
        self.response_format = ResponseFormat::Json;
        self
    }

    /// Asks for JSON following the schema.
    pub fn with_json_schema(mut self, name: impl Into<String>, schema: Value) -> Self {
        self.response_format = ResponseFormat::JsonSchema {
            name: name.into(),
            schema,
        };
        self
    }

    pub fn with_tool(mut self, tool: Tool) -> Self {
        self.tools.push(tool);
        self
    }

    pub fn with_tool_choice(mut self, choice: ToolChoice) -> Self {
        self.tool_choice = choice;
        self
    }

    /// Adds a turn to the conversation, typically [`Answer::message`].
    pub fn with_message(mut self, message: Message) -> Self {
        self.messages.push(message);
        self
    }

    /// Answers the calls of the last turn, all in one message.
    pub fn with_tool_results(self, results: impl IntoIterator<Item = ToolResult>) -> Self {
        self.with_message(Message {
            role: Role::User,
            parts: results.into_iter().map(Part::ToolResult).collect(),
        })
    }

    /// Whether the request needs more than plain text going in and out.
    pub(crate) fn is_structured(&self) -> bool {
        self.response_format != ResponseFormat::Text
            || !self.tools.is_empty()
            || self.messages.iter().any(|message| {
                message
                    .parts
                    .iter()
                    .any(|part| matches!(part, Part::ToolCall(_) | Part::ToolResult(_)))
            })
    }
}

/// What arrives while an answer is being produced.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum StreamEvent {
    /// The model is thinking. Sent at most once, and only before the first chunk.
    Thinking,
    /// The next piece of the answer.
    Chunk(String),
}
