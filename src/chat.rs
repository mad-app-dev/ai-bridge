//! A protocol independent chat request.

use base64::Engine as _;

use crate::ReasoningLevel;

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
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    pub role: Role,
    pub parts: Vec<Part>,
}

/// What to ask a model.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ChatRequest {
    pub model: String,
    pub system: Option<String>,
    pub messages: Vec<Message>,
    pub reasoning: ReasoningLevel,
    /// `None` streams whenever the model is able to.
    pub stream: Option<bool>,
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
