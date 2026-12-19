//! Capabilities of the services whose model lists give names and nothing else.
//!
//! Described by rule rather than by a table of names: a model released later is then
//! described as its family is, and a test request settles anything a rule gets wrong.

use crate::{ModelInfo, ProviderKind};

const GROQ_NOT_CHAT: &[&str] = &["whisper", "tts", "orpheus", "-guard-"];
const GROQ_REASONS: &[&str] = &["gpt-oss", "qwen", "minimax", "-r1", "think"];
const GROQ_SEES: &[&str] = &["qwen", "vision", "-vl", "llava"];

const QWEN_NOT_CHAT: &[&str] = &[
    "embedding",
    "rerank",
    "tts",
    "asr",
    "paraformer",
    "cosyvoice",
    "sambert",
    "omni",
    "wanx",
    "wan2",
    "-image",
];
const QWEN_WITHOUT_THINKING: &[&str] = &["qwen1", "qwen2", "-mt-", "math"];
const QWEN_SEES: &[&str] = &["-vl", "vision", "ocr"];

const GEMINI_NOT_CHAT: &[&str] = &[
    "embedding",
    "imagen",
    "veo",
    "lyria",
    "-tts",
    "aqa",
    "-live",
    "audio",
    "-image",
];
const GEMINI_WITHOUT_THINKING: &[&str] = &["gemini-1", "gemini-2.0", "gemma"];

// Spelled out one by one: a bare "claude-3" would also catch claude-3-7, which thinks.
const CLAUDE_WITHOUT_THINKING: &[&str] = &[
    "claude-2",
    "claude-instant",
    "claude-3-5",
    "claude-3-opus",
    "claude-3-sonnet",
    "claude-3-haiku",
];

fn matches(name: &str, markers: &[&str]) -> bool {
    markers.iter().any(|marker| name.contains(marker))
}

/// What is known about the model, or `None` when the provider's own list is to be read.
pub(crate) fn describe(kind: ProviderKind, id: &str) -> Option<ModelInfo> {
    let name = id.to_lowercase();
    // Every described model streams; `text` and `vision` both false means "not a chat model".
    let entry = |id: &str, reasoning, text, vision| ModelInfo {
        id: id.to_string(),
        reasoning,
        streaming: text,
        text,
        vision,
        ..ModelInfo::default()
    };
    let not_chat = |id: &str| entry(id, false, false, false);
    Some(match kind {
        ProviderKind::DeepSeek => entry(id, true, true, name.contains("vision")),
        ProviderKind::Groq if matches(&name, GROQ_NOT_CHAT) => not_chat(id),
        ProviderKind::Groq => entry(
            id,
            matches(&name, GROQ_REASONS),
            true,
            matches(&name, GROQ_SEES),
        ),
        ProviderKind::Qwen if matches(&name, QWEN_NOT_CHAT) => not_chat(id),
        ProviderKind::Qwen => entry(
            id,
            !matches(&name, QWEN_WITHOUT_THINKING),
            true,
            matches(&name, QWEN_SEES),
        ),
        ProviderKind::Gemini => {
            // The list says "models/gemini-…" while requests use the bare name.
            let bare = id.strip_prefix("models/").unwrap_or(id);
            let name = bare.to_lowercase();
            if matches(&name, GEMINI_NOT_CHAT) {
                not_chat(bare)
            } else {
                entry(bare, !matches(&name, GEMINI_WITHOUT_THINKING), true, true)
            }
        }
        ProviderKind::Anthropic => entry(id, !matches(&name, CLAUDE_WITHOUT_THINKING), true, true),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn known(kind: ProviderKind, id: &str) -> ModelInfo {
        describe(kind, id).expect("a described provider")
    }

    #[test]
    fn leaves_providers_that_describe_themselves_alone() {
        for kind in [
            ProviderKind::Llm7,
            ProviderKind::OpenAi,
            ProviderKind::LmStudio,
        ] {
            assert_eq!(describe(kind, "anything"), None);
        }
    }

    #[test]
    fn deepseek_reasons_and_only_vision_names_see() {
        let chat = known(ProviderKind::DeepSeek, "deepseek-v9-pro");
        assert!(chat.reasoning && chat.streaming && chat.text && !chat.vision && !chat.free);
        assert!(known(ProviderKind::DeepSeek, "deepseek-v4-flash-vision").vision);
    }

    #[test]
    fn groq_drops_what_is_not_a_chat_model() {
        for id in [
            "whisper-large-v3",
            "canopylabs/orpheus-v1",
            "meta/llama-guard-4",
        ] {
            let model = known(ProviderKind::Groq, id);
            assert!(!model.text && !model.vision, "{id}");
        }
        // Ends in the same letters as a guard model and is an ordinary chat model.
        assert!(known(ProviderKind::Groq, "openai/gpt-oss-safeguard-20b").text);
    }

    #[test]
    fn groq_reasoning_and_vision_follow_the_family() {
        let oss = known(ProviderKind::Groq, "openai/gpt-oss-120b");
        assert!(oss.reasoning && !oss.vision);
        let llama = known(ProviderKind::Groq, "llama-3.3-70b-versatile");
        assert!(!llama.reasoning && llama.text);
        assert!(known(ProviderKind::Groq, "qwen/qwen3.8-27b").vision);
    }

    #[test]
    fn qwen_thinks_unless_it_is_old_or_specialised() {
        assert!(known(ProviderKind::Qwen, "qwen3-max").reasoning);
        for id in ["qwen2-72b", "qwen-mt-plus", "qwen-math-plus"] {
            assert!(!known(ProviderKind::Qwen, id).reasoning, "{id}");
        }
        assert!(known(ProviderKind::Qwen, "qwen-vl-max").vision);
        assert!(!known(ProviderKind::Qwen, "text-embedding-v4").text);
    }

    #[test]
    fn gemini_names_lose_the_resource_prefix() {
        let pro = known(ProviderKind::Gemini, "models/gemini-3.1-pro");
        assert_eq!(pro.id, "gemini-3.1-pro");
        assert!(pro.reasoning && pro.text && pro.vision);
        assert!(!known(ProviderKind::Gemini, "models/gemma-4-27b").reasoning);
        assert!(!known(ProviderKind::Gemini, "models/imagen-4").text);
    }

    #[test]
    fn claude_thinks_from_3_7_on() {
        assert!(known(ProviderKind::Anthropic, "claude-3-7-sonnet").reasoning);
        assert!(known(ProviderKind::Anthropic, "claude-opus-5-5").reasoning);
        for id in ["claude-3-5-sonnet", "claude-3-haiku-20240307", "claude-2.1"] {
            let model = known(ProviderKind::Anthropic, id);
            assert!(!model.reasoning && model.vision, "{id}");
        }
    }
}
