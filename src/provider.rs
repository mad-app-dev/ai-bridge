use crate::protocol::{Dialect, Protocol};

/// An entry of the service list.
///
/// New entries are appended at the end: stored configurations keep this order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ProviderKind {
    Llm7,
    OpenAi,
    DeepSeek,
    Groq,
    Qwen,
    Gemini,
    Anthropic,
    LmStudio,
    OpenAiCompatible,
    AnthropicCompatible,
}

struct Info {
    id: &'static str,
    name: &'static str,
    protocol: Protocol,
    base_url: &'static str,
    /// Where a key is obtained, empty when there is no such page.
    token_url: &'static str,
    /// Whether the stored model list says what each model can do.
    describes_models: bool,
    dialect: Dialect,
    /// Whether a fresh entry of this provider starts out proxied.
    proxy_by_default: bool,
}

impl ProviderKind {
    pub const ALL: [ProviderKind; 10] = [
        Self::Llm7,
        Self::OpenAi,
        Self::DeepSeek,
        Self::Groq,
        Self::Qwen,
        Self::Gemini,
        Self::Anthropic,
        Self::LmStudio,
        Self::OpenAiCompatible,
        Self::AnthropicCompatible,
    ];

    fn info(self) -> Info {
        let entry = |id, name, protocol, base_url, token_url| Info {
            id,
            name,
            protocol,
            base_url,
            token_url,
            describes_models: true,
            dialect: Dialect::Effort,
            proxy_by_default: false,
        };
        use Protocol::{Anthropic, LmStudio, OpenAi};
        match self {
            Self::Llm7 => Info {
                dialect: Dialect::WhenAsked,
                ..entry(
                    "llm7",
                    "LLM7",
                    OpenAi,
                    "https://api.llm7.io/v1",
                    "https://token.llm7.io",
                )
            },
            Self::OpenAi => Info {
                describes_models: false,
                ..entry(
                    "openai",
                    "OpenAI",
                    OpenAi,
                    "https://api.openai.com/v1",
                    "https://platform.openai.com/api-keys",
                )
            },
            Self::DeepSeek => Info {
                dialect: Dialect::ThinkingObject,
                ..entry(
                    "deepseek",
                    "DeepSeek",
                    OpenAi,
                    "https://api.deepseek.com",
                    "https://platform.deepseek.com/api_keys",
                )
            },
            // Groq and Anthropic refuse some countries outright, hence the proxy default.
            Self::Groq => Info {
                proxy_by_default: true,
                ..entry(
                    "groq",
                    "Groq",
                    OpenAi,
                    "https://api.groq.com/openai/v1",
                    "https://console.groq.com/keys",
                )
            },
            Self::Qwen => Info {
                dialect: Dialect::EnableThinking,
                ..entry(
                    "qwen",
                    "Qwen",
                    OpenAi,
                    "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
                    "https://home.qwencloud.com/api-keys",
                )
            },
            Self::Gemini => entry(
                "gemini",
                "Gemini",
                OpenAi,
                "https://generativelanguage.googleapis.com/v1beta/openai",
                "https://aistudio.google.com/apikey",
            ),
            Self::Anthropic => Info {
                proxy_by_default: true,
                ..entry(
                    "anthropic",
                    "Anthropic",
                    Anthropic,
                    "https://api.anthropic.com/v1",
                    "https://platform.claude.com/settings/keys",
                )
            },
            Self::LmStudio => Info {
                ..entry(
                    "lmstudio",
                    "LM Studio",
                    LmStudio,
                    "http://localhost:1234",
                    "",
                )
            },
            Self::OpenAiCompatible => Info {
                describes_models: false,
                ..entry(
                    "openai-compatible",
                    "OpenAI compatible",
                    OpenAi,
                    "http://localhost:1234/v1",
                    "",
                )
            },
            Self::AnthropicCompatible => Info {
                describes_models: false,
                ..entry(
                    "anthropic-compatible",
                    "Anthropic compatible",
                    Anthropic,
                    "http://localhost:1234",
                    "",
                )
            },
        }
    }

    pub fn id(self) -> &'static str {
        self.info().id
    }

    /// Unknown names fall back to the first provider.
    pub fn by_id(id: &str) -> Self {
        Self::find(id).unwrap_or(Self::Llm7)
    }

    /// Also finds a provider by a name it was stored under before.
    pub(crate) fn find(id: &str) -> Option<Self> {
        let id = if id == "claude" { "anthropic" } else { id };
        Self::ALL.into_iter().find(|kind| kind.id() == id)
    }

    /// The brand name, or an English description for the "compatible" entries.
    pub fn name(self) -> &'static str {
        self.info().name
    }

    pub fn protocol(self) -> Protocol {
        self.info().protocol
    }

    /// The default address; the user may set another for any provider.
    pub fn base_url(self) -> &'static str {
        self.info().base_url
    }

    pub fn token_url(self) -> Option<&'static str> {
        Some(self.info().token_url).filter(|url| !url.is_empty())
    }

    pub fn describes_models(self) -> bool {
        self.info().describes_models
    }

    pub fn proxy_by_default(self) -> bool {
        self.info().proxy_by_default
    }

    pub(crate) fn dialect(self) -> Dialect {
        self.info().dialect
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_unique_and_round_trip() {
        for kind in ProviderKind::ALL {
            assert_eq!(ProviderKind::by_id(kind.id()), kind);
        }
        assert_eq!(ProviderKind::by_id("gone"), ProviderKind::Llm7);
        assert_eq!(ProviderKind::by_id("claude"), ProviderKind::Anthropic);
    }

    #[test]
    fn the_blocked_services_start_proxied() {
        for kind in ProviderKind::ALL {
            let blocked = matches!(kind, ProviderKind::Groq | ProviderKind::Anthropic);
            assert_eq!(kind.proxy_by_default(), blocked, "{}", kind.id());
        }
    }
}
