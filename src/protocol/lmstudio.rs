//! The native LM Studio REST API (`/api/v1`).

use serde_json::{json, Value};

use super::{bearer, trimmed, Delta, Variant, Wire};
use crate::diagnosis::{message_of, shorten};
use crate::model::sort_models;
use crate::{ChatRequest, Error, ModelInfo, Part, ProviderKind, ReasoningLevel, Role};

pub(super) struct LmStudioWire;

/// Users often paste the OpenAI compatible address, so a version suffix is dropped.
fn endpoint(base: &str, path: &str) -> String {
    let base = trimmed(base);
    let base = base
        .strip_suffix("/api/v1")
        .or_else(|| base.strip_suffix("/v1"))
        .unwrap_or(base);
    format!("{base}/api/v1/{path}")
}

impl Wire for LmStudioWire {
    fn chat_url(&self, base: &str) -> String {
        endpoint(base, "chat")
    }

    fn models_url(&self, base: &str) -> String {
        endpoint(base, "models")
    }

    fn headers(&self, _kind: ProviderKind, api_key: &str) -> Vec<(&'static str, String)> {
        bearer(api_key).into_iter().collect()
    }

    fn body(
        &self,
        _kind: ProviderKind,
        request: &ChatRequest,
        variant: Variant,
        stream: bool,
        max_tokens: Option<u32>,
    ) -> Value {
        let mut body = json!({
            "model": request.model,
            "input": input(request),
            "stream": stream,
            // The server otherwise keeps a copy of every conversation.
            "store": false,
        });
        if let Some(system) = &request.system {
            body["system_prompt"] = system.clone().into();
        }
        if let Some(effort) = variant.effort {
            body["reasoning"] = effort.into();
        }
        if let Some(limit) = max_tokens {
            body["max_output_tokens"] = limit.into();
        }
        body
    }

    fn answer(&self, body: &Value) -> Result<String, Error> {
        if let Some(reported) = message_of(body) {
            return Err(Error::Service(reported));
        }
        let output = body
            .get("output")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::Service(shorten(&body.to_string())))?;
        let text: String = output
            .iter()
            .filter(|item| item["type"] == "message")
            .filter_map(|item| item["content"].as_str())
            .collect();
        if text.trim().is_empty() {
            Err(Error::Empty)
        } else {
            Ok(text)
        }
    }

    fn delta(&self, payload: &Value) -> Option<Delta> {
        match payload.get("type").and_then(Value::as_str)? {
            "message.delta" => payload
                .get("content")
                .and_then(Value::as_str)
                .filter(|content| !content.is_empty())
                .map(|content| Delta::Text(content.to_string())),
            "reasoning.start" | "reasoning.delta" => Some(Delta::Thinking),
            "error" => Some(Delta::Failure(
                message_of(payload).unwrap_or_else(|| shorten(&payload.to_string())),
            )),
            _ => None,
        }
    }

    fn models(&self, _kind: ProviderKind, body: &Value) -> Vec<ModelInfo> {
        let Some(entries) = body.get("models").and_then(Value::as_array) else {
            return Vec::new();
        };
        let mut models: Vec<ModelInfo> = entries
            .iter()
            .filter(|model| model["type"] == "llm")
            .filter_map(|model| {
                let id = model.get("key")?.as_str()?;
                let reasoning = model.pointer("/capabilities/reasoning");
                let options = reasoning
                    .and_then(|reasoning| reasoning.get("allowed_options"))
                    .and_then(Value::as_array)
                    .map(|options| {
                        options
                            .iter()
                            .filter_map(Value::as_str)
                            .map(str::to_string)
                            .collect()
                    })
                    .unwrap_or_default();
                Some(ModelInfo {
                    id: id.to_string(),
                    reasoning: reasoning.is_some(),
                    free: false,
                    streaming: true,
                    text: true,
                    vision: model.pointer("/capabilities/vision") == Some(&Value::Bool(true)),
                    reasoning_options: options,
                })
            })
            .collect();
        sort_models(&mut models);
        models
    }

    fn reasoning_chain(
        &self,
        _kind: ProviderKind,
        level: ReasoningLevel,
        model: Option<&ModelInfo>,
    ) -> Vec<Variant> {
        let options = model.map(|model| model.reasoning_options.as_slice());
        let takes = |value: &str| {
            options
                .filter(|options| !options.is_empty())
                .map(|options| options.iter().any(|option| option == value))
        };
        match level.effort() {
            // Some models only know "off" and "on", others only the three levels.
            Some(effort) => match takes(effort) {
                Some(true) => vec![Variant::effort(effort)],
                Some(false) => vec![Variant::effort("on")],
                None => vec![Variant::effort(effort), Variant::effort("on")],
            },
            None => match takes("off") {
                Some(false) if takes("low") == Some(true) => {
                    vec![Variant::effort("low"), Variant::SILENT]
                }
                Some(false) => vec![Variant::SILENT],
                _ => vec![Variant::effort("off"), Variant::SILENT],
            },
        }
    }
}

/// A single prompt is a string; anything richer is a list of typed items. The API takes one
/// turn per request, so earlier turns are folded into the text.
fn input(request: &ChatRequest) -> Value {
    if let [message] = request.messages.as_slice() {
        if let [Part::Text(text)] = message.parts.as_slice() {
            return text.clone().into();
        }
    }
    let history = request.messages.len() > 1;
    request
        .messages
        .iter()
        .flat_map(|message| {
            let speaker = match message.role {
                Role::User => "User",
                Role::Assistant => "Assistant",
            };
            message.parts.iter().map(move |part| match part {
                Part::Text(text) if history => {
                    json!({"type": "text", "content": format!("{speaker}: {text}")})
                }
                Part::Text(text) => json!({"type": "text", "content": text}),
                Part::Image(image) => json!({"type": "image", "data_url": image.data_url()}),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Image;

    #[test]
    fn accepts_the_address_in_any_of_its_usual_forms() {
        for base in [
            "http://localhost:1234",
            "http://localhost:1234/v1/",
            "http://localhost:1234/api/v1",
        ] {
            assert_eq!(
                LmStudioWire.chat_url(base),
                "http://localhost:1234/api/v1/chat"
            );
        }
    }

    #[test]
    fn spells_the_request() {
        let body = |request: &ChatRequest, variant| {
            LmStudioWire.body(ProviderKind::LmStudio, request, variant, false, None)
        };
        let plain = ChatRequest::user("m", "p");
        assert_eq!(
            body(&plain, Variant::effort("off")),
            json!({"model": "m", "input": "p", "stream": false, "store": false, "reasoning": "off"})
        );
        let picture = plain.with_image(Image::png(vec![0, 0, 0]));
        assert_eq!(
            body(&picture, Variant::SILENT)["input"],
            json!([
                {"type": "text", "content": "p"},
                {"type": "image", "data_url": "data:image/png;base64,AAAA"}
            ])
        );
    }

    #[test]
    fn reads_the_model_list() {
        let body = json!({"models": [
            {"type": "llm", "key": "see", "capabilities": {
                "vision": true, "reasoning": {"allowed_options": ["off", "on"]}}},
            {"type": "llm", "key": "blind", "capabilities": {"vision": false}},
            {"type": "embedding", "key": "embed"}
        ]});
        let models = LmStudioWire.models(ProviderKind::LmStudio, &body);
        assert_eq!(models.len(), 2);
        assert!(!models[0].vision && !models[0].reasoning && models[0].streaming);
        assert!(models[1].vision && models[1].reasoning);
        assert_eq!(models[1].reasoning_options, ["off", "on"]);
    }

    #[test]
    fn asks_in_the_values_the_model_takes() {
        let model = |options: &[&str]| ModelInfo {
            reasoning_options: options.iter().map(|option| option.to_string()).collect(),
            ..ModelInfo::plain("m")
        };
        let chain = |level, model: &ModelInfo| {
            LmStudioWire
                .reasoning_chain(ProviderKind::LmStudio, level, Some(model))
                .into_iter()
                .map(|variant| variant.effort)
                .collect::<Vec<_>>()
        };
        let switch = model(&["off", "on"]);
        assert_eq!(chain(ReasoningLevel::Medium, &switch), [Some("on")]);
        assert_eq!(chain(ReasoningLevel::None, &switch), [Some("off"), None]);
        let levels = model(&["low", "medium", "high"]);
        assert_eq!(chain(ReasoningLevel::High, &levels), [Some("high")]);
        assert_eq!(chain(ReasoningLevel::None, &levels), [Some("low"), None]);
        let unknown = model(&[]);
        assert_eq!(
            chain(ReasoningLevel::Low, &unknown),
            [Some("low"), Some("on")]
        );
    }

    #[test]
    fn reads_the_stream_events_and_the_answer() {
        let delta = |json: &str| LmStudioWire.delta(&serde_json::from_str(json).unwrap());
        assert_eq!(
            delta(r#"{"type":"message.delta","content":"Hi"}"#),
            Some(Delta::Text("Hi".into()))
        );
        assert_eq!(
            delta(r#"{"type":"reasoning.start"}"#),
            Some(Delta::Thinking)
        );
        assert_eq!(delta(r#"{"type":"chat.end","result":{}}"#), None);
        assert_eq!(
            delta(r#"{"type":"error","error":{"message":"boom"}}"#),
            Some(Delta::Failure("boom".into()))
        );
        let answer = json!({"output": [
            {"type": "reasoning", "content": "hm"},
            {"type": "message", "content": "Hello"}
        ]});
        assert_eq!(LmStudioWire.answer(&answer), Ok("Hello".into()));
    }
}
