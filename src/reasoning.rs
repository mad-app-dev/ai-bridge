use serde::{Deserialize, Serialize};

/// How hard the model is asked to think before it answers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum ReasoningLevel {
    #[default]
    None,
    Low,
    Medium,
    High,
}

impl ReasoningLevel {
    pub const ALL: [ReasoningLevel; 4] = [Self::None, Self::Low, Self::Medium, Self::High];

    /// The value the services read, absent when no reasoning is asked for.
    pub fn effort(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::Low => Some("low"),
            Self::Medium => Some("medium"),
            Self::High => Some("high"),
        }
    }
}
