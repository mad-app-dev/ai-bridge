use serde::{Deserialize, Serialize};

/// What is known about one model of a service.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ModelInfo {
    pub id: String,
    pub reasoning: bool,
    pub free: bool,
    pub streaming: bool,
    /// Accepts text.
    pub text: bool,
    /// Accepts images.
    pub vision: bool,
    /// The reasoning values the service says this model takes; empty when it does not say.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub reasoning_options: Vec<String>,
}

impl ModelInfo {
    /// A model nothing is known about: offered for text and images alike.
    pub fn plain(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            text: true,
            vision: true,
            ..Self::default()
        }
    }

    /// This entry updated with what a test request proved. Vision is only ever added: a
    /// test without a picture says nothing about pictures.
    pub(crate) fn tested(mut self, reasoning: bool, streaming: bool, vision: bool) -> Self {
        self.reasoning = reasoning;
        self.streaming = streaming;
        self.vision |= vision;
        self
    }
}

/// Free models first, then by name regardless of case.
pub(crate) fn sort_models(models: &mut [ModelInfo]) {
    models.sort_by_cached_key(|model| (!model.free, model.id.to_lowercase()));
}
