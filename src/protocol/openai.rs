use serde_json::{json, Map, Value};

use super::{bearer, trimmed, Delta, Dialect, Thinking, Variant, Wire};
use crate::diagnosis::{message_of, shorten};
use crate::model::sort_models;
use crate::{
    known_models, ChatRequest, Error, Message, ModelInfo, Part, ProviderKind, ReasoningLevel, Role,
};

/// The llm7.io name of its free tier.
const FREE_TIER: &str = "turbo";

pub(super) struct OpenAiWire;

impl Wire for OpenAiWire {
    fn chat_url(&self, base: &str) -> String {
        format!("{}/chat/completions", trimmed(base))
    }

    fn models_url(&self, base: &str) -> String {
        format!("{}/models", trimmed(base))
    }

    fn headers(&self, _kind: ProviderKind, api_key: &str) -> Vec<(&'static str, String)> {
        bearer(api_key).into_iter().collect()
    }

    fn body(
        &self,
        kind: ProviderKind,
        request: &ChatRequest,
        variant: Variant,
        stream: bool,
        max_tokens: Option<u32>,
    ) -> Value {
        let mut messages: Vec<Value> = request
            .system
            .iter()
            .map(|system| json!({"role": "system", "content": system}))
            .collect();
        messages.extend(request.messages.iter().map(message));
        let mut body = json!({
            "model": request.model,
            "messages": messages,
            "stream": stream,
        });
        if let Some(effort) = variant.effort {
            body["reasoning_effort"] = effort.into();
        }
        if let Some(thinking) = variant.thinking {
            let on = thinking != Thinking::Off;
            if kind.dialect() == Dialect::EnableThinking {
                body["enable_thinking"] = on.into();
            } else {
                body["thinking"] = json!({"type": if on { "enabled" } else { "disabled" }});
            }
        }
        if let Some(limit) = max_tokens {
            body["max_tokens"] = limit.into();
        }
        body
    }

    fn answer(&self, body: &Value) -> Result<String, Error> {
        if let Some(reported) = message_of(body) {
            return Err(Error::Service(reported));
        }
        let choices = match body.get("choices") {
            Some(choices) => choices
                .as_array()
                .ok_or_else(|| Error::Service(shorten(&body.to_string())))?,
            None => return Err(Error::Empty),
        };
        choices
            .first()
            .and_then(|choice| choice.pointer("/message/content"))
            .and_then(Value::as_str)
            .filter(|content| !content.trim().is_empty())
            .map(str::to_string)
            .ok_or(Error::Empty)
    }

    fn delta(&self, payload: &Value) -> Option<Delta> {
        if let Some(reported) = message_of(payload) {
            return Some(Delta::Failure(reported));
        }
        let delta = payload.pointer("/choices/0/delta")?;
        if let Some(content) = delta.get("content").and_then(Value::as_str) {
            if !content.is_empty() {
                return Some(Delta::Text(content.to_string()));
            }
        }
        // Reasoning models stream their thinking in a field with no agreed name.
        ["reasoning_content", "reasoning"]
            .iter()
            .filter_map(|field| delta.get(*field).and_then(Value::as_str))
            .any(|thinking| !thinking.is_empty())
            .then_some(Delta::Thinking)
    }

    fn models(&self, kind: ProviderKind, body: &Value) -> Vec<ModelInfo> {
        data_models(kind, body)
    }

    fn reasoning_chain(
        &self,
        kind: ProviderKind,
        level: ReasoningLevel,
        _model: Option<&ModelInfo>,
    ) -> Vec<Variant> {
        let dialect = kind.dialect();
        if let Some(effort) = level.effort() {
            let thinking = matches!(dialect, Dialect::ThinkingObject | Dialect::EnableThinking)
                .then_some(Thinking::On);
            return vec![Variant {
                effort: Some(effort),
                thinking,
            }];
        }
        match dialect {
            Dialect::WhenAsked => vec![Variant::SILENT],
            // "none" is the value that matters; "minimal" already means "think a little".
            Dialect::Effort => vec![
                Variant::effort("none"),
                Variant::effort("minimal"),
                Variant::SILENT,
            ],
            Dialect::ThinkingObject | Dialect::EnableThinking => {
                vec![Variant::thinking(Thinking::Off), Variant::SILENT]
            }
        }
    }
}

/// A plain prompt stays a string: a gateway that has never seen the list form keeps
/// answering the requests it always did.
fn message(message: &Message) -> Value {
    let role = match message.role {
        Role::User => "user",
        Role::Assistant => "assistant",
    };
    let content = match message.parts.as_slice() {
        [Part::Text(text)] => Value::from(text.clone()),
        parts => parts
            .iter()
            .map(|part| match part {
                Part::Text(text) => json!({"type": "text", "text": text}),
                Part::Image(image) => {
                    json!({"type": "image_url", "image_url": {"url": image.data_url()}})
                }
            })
            .collect(),
    };
    json!({"role": role, "content": content})
}

/// Reads a `{"data": [...]}` model list, the shape OpenAI and Anthropic share. Models that
/// cannot answer with text, or serve neither text nor images, are left out.
pub(super) fn data_models(kind: ProviderKind, body: &Value) -> Vec<ModelInfo> {
    let Some(data) = body.get("data").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut models: Vec<ModelInfo> = data
        .iter()
        .filter_map(Value::as_object)
        .filter_map(|model| {
            let id = model.get("id")?.as_str()?;
            if !names(model, "output", "text") {
                return None;
            }
            Some(
                known_models::describe(kind, id).unwrap_or_else(|| ModelInfo {
                    id: id.to_string(),
                    reasoning: flag(model, "reasoning"),
                    free: model.get("tier").and_then(Value::as_str) == Some(FREE_TIER),
                    streaming: flag(model, "stream") || flag(model, "streaming"),
                    text: names(model, "input", "text"),
                    vision: names(model, "input", "image"),
                    reasoning_options: Vec::new(),
                }),
            )
        })
        .filter(|model| model.text || model.vision)
        .collect();
    sort_models(&mut models);
    models
}

/// Silence about modalities is a yes; a list of them without the one asked about is a no.
fn names(model: &Map<String, Value>, side: &str, modality: &str) -> bool {
    let declared = model
        .get("modalities")
        .and_then(|modalities| modalities.get(side))
        .and_then(Value::as_array);
    match declared {
        Some(declared) if !declared.is_empty() => declared
            .iter()
            .filter_map(Value::as_str)
            .any(|entry| entry.eq_ignore_ascii_case(modality)),
        _ => true,
    }
}

/// A capability stated at the top level or under `capabilities`.
fn flag(model: &Map<String, Value>, name: &str) -> bool {
    let is_true = |value: Option<&Value>| match value {
        Some(Value::Bool(flag)) => *flag,
        Some(Value::String(text)) => text.eq_ignore_ascii_case("true"),
        _ => false,
    };
    is_true(model.get(name))
        || is_true(
            model
                .get("capabilities")
                .and_then(|capabilities| capabilities.get(name)),
        )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Image;

    fn body(kind: ProviderKind, request: &ChatRequest, variant: Variant) -> Value {
        OpenAiWire.body(kind, request, variant, false, None)
    }

    #[test]
    fn a_prompt_without_a_picture_is_a_plain_string() {
        let request = ChatRequest::user("gpt-oss:20b", "Shorten this");
        let body = body(ProviderKind::Llm7, &request, Variant::SILENT);
        assert_eq!(
            body,
            json!({
                "model": "gpt-oss:20b",
                "messages": [{"role": "user", "content": "Shorten this"}],
                "stream": false
            })
        );
    }

    #[test]
    fn a_picture_turns_the_content_into_parts_with_the_prompt_first() {
        let request = ChatRequest::user("m", "p").with_image(Image::png(vec![0, 0, 0]));
        let body = body(ProviderKind::OpenAi, &request, Variant::SILENT);
        assert_eq!(
            body["messages"][0]["content"],
            json!([
                {"type": "text", "text": "p"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
            ])
        );
    }

    #[test]
    fn each_dialect_spells_the_switch_its_own_way() {
        let request = ChatRequest::user("m", "p");
        let chain = |kind, level| OpenAiWire.reasoning_chain(kind, level, None);
        let first = |kind, level| body(kind, &request, chain(kind, level)[0]);

        let off = first(ProviderKind::DeepSeek, ReasoningLevel::None);
        assert_eq!(off["thinking"], json!({"type": "disabled"}));
        assert!(off.get("reasoning_effort").is_none());
        let on = first(ProviderKind::DeepSeek, ReasoningLevel::Medium);
        assert_eq!(on["thinking"], json!({"type": "enabled"}));
        assert_eq!(on["reasoning_effort"], "medium");

        let off = first(ProviderKind::Qwen, ReasoningLevel::None);
        assert_eq!(off["enable_thinking"], false);
        assert!(off.get("thinking").is_none());
        let on = first(ProviderKind::Qwen, ReasoningLevel::Low);
        assert_eq!(on["enable_thinking"], true);
        assert_eq!(on["reasoning_effort"], "low");

        for kind in [
            ProviderKind::OpenAi,
            ProviderKind::Groq,
            ProviderKind::Gemini,
        ] {
            assert_eq!(
                chain(kind, ReasoningLevel::None),
                [
                    Variant::effort("none"),
                    Variant::effort("minimal"),
                    Variant::SILENT
                ]
            );
            assert_eq!(chain(kind, ReasoningLevel::High), [Variant::effort("high")]);
        }
        assert_eq!(
            chain(ProviderKind::Llm7, ReasoningLevel::None),
            [Variant::SILENT]
        );
    }

    #[test]
    fn tells_thinking_apart_from_the_answer() {
        let delta = |json: &str| OpenAiWire.delta(&serde_json::from_str(json).unwrap());
        assert_eq!(
            delta(r#"{"choices":[{"delta":{"content":"Hi"}}]}"#),
            Some(Delta::Text("Hi".into()))
        );
        for field in ["reasoning", "reasoning_content"] {
            let json = format!(r#"{{"choices":[{{"delta":{{"content":"","{field}":"hm"}}}}]}}"#);
            assert_eq!(delta(&json), Some(Delta::Thinking));
        }
        assert_eq!(
            delta(r#"{"choices":[{"delta":{"role":"assistant"}}]}"#),
            None
        );
        assert_eq!(delta(r#"{"choices":[]}"#), None);
        assert_eq!(
            delta(r#"{"error":{"message":"Rate limit exceeded."}}"#),
            Some(Delta::Failure("Rate limit exceeded.".into()))
        );
    }

    #[test]
    fn reads_the_answer_and_reports_an_empty_one() {
        let answer = |json: &str| OpenAiWire.answer(&serde_json::from_str(json).unwrap());
        assert_eq!(
            answer(r#"{"choices":[{"message":{"content":"Hello"}}]}"#),
            Ok("Hello".into())
        );
        for empty in [
            r#"{"choices":[]}"#,
            r#"{}"#,
            r#"{"choices":[{"message":{"content":"  "}}]}"#,
            r#"{"choices":[{"message":{"content":null}}]}"#,
        ] {
            assert_eq!(answer(empty), Err(Error::Empty), "{empty}");
        }
    }

    fn parse(json: &str) -> Vec<ModelInfo> {
        data_models(ProviderKind::Llm7, &serde_json::from_str(json).unwrap())
    }

    fn ids(models: &[ModelInfo]) -> Vec<&str> {
        models.iter().map(|model| model.id.as_str()).collect()
    }

    #[test]
    fn free_models_come_first_and_each_group_is_sorted() {
        let models = parse(
            r#"{"data":[{"id":"zeta","tier":"turbo"},{"id":"Beta"},{"id":"alpha"},
                {"id":"gamma","tier":"turbo"}]}"#,
        );
        assert_eq!(ids(&models), ["gamma", "zeta", "alpha", "Beta"]);
        assert!(models[0].free && !models[2].free);
    }

    #[test]
    fn reads_capabilities_from_either_level() {
        let models = parse(
            r#"{"data":[{"id":"a","reasoning":true,"stream":true},
                {"id":"b","capabilities":{"reasoning":true,"streaming":true}},{"id":"c"}]}"#,
        );
        assert!(models[0].reasoning && models[0].streaming);
        assert!(models[1].reasoning && models[1].streaming);
        assert!(!models[2].reasoning && !models[2].streaming);
    }

    #[test]
    fn modalities_decide_which_flow_a_model_serves() {
        let models = parse(
            r#"{"data":[
                {"id":"both","modalities":{"input":["text","image"]}},
                {"id":"see","modalities":{"input":["image"]}},
                {"id":"read","modalities":{"input":["TEXT"]}},
                {"id":"neither","modalities":{"input":["audio"]}},
                {"id":"draws","modalities":{"output":["image"]}},
                {"id":"mixed","modalities":{"output":["text","audio"]}},
                {"id":"silent","modalities":{"input":[]}}]}"#,
        );
        assert_eq!(ids(&models), ["both", "mixed", "read", "see", "silent"]);
        let find = |id: &str| models.iter().find(|model| model.id == id).unwrap();
        assert!(find("see").vision && !find("see").text);
        assert!(find("read").text && !find("read").vision);
        assert!(find("silent").text && find("silent").vision);
    }

    #[test]
    fn survives_rubbish() {
        for json in [
            r#"{}"#,
            r#"{"data":{}}"#,
            r#"[1]"#,
            r#"{"data":[1,{},{"id":5}]}"#,
        ] {
            assert!(parse(json).is_empty(), "{json}");
        }
    }
}
