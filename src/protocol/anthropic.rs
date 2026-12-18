//! The Anthropic Messages API and the gateways that imitate it.

use serde_json::{json, Value};

use super::{openai, trimmed, Delta, Thinking, Variant, Wire};
use crate::diagnosis::{message_of, shorten};
use crate::{ChatRequest, Error, Message, ModelInfo, Part, ProviderKind, ReasoningLevel, Role};

const VERSION: &str = "2023-06-01";
/// The protocol requires a limit; thinking counts against it, hence the room.
const MAX_TOKENS: u32 = 16_000;
/// For models whose own ceiling is below the default above.
const SMALL_MAX_TOKENS: u32 = 4_096;

pub(super) struct AnthropicWire;

/// Accepts the address both with and without the version segment.
fn endpoint(base: &str, path: &str) -> String {
    let base = trimmed(base);
    if base.ends_with("/v1") {
        format!("{base}/{path}")
    } else {
        format!("{base}/v1/{path}")
    }
}

impl Wire for AnthropicWire {
    fn chat_url(&self, base: &str) -> String {
        endpoint(base, "messages")
    }

    fn models_url(&self, base: &str) -> String {
        // The list is paginated, newest first, with twenty entries by default.
        format!("{}?limit=1000", endpoint(base, "models"))
    }

    fn headers(&self, kind: ProviderKind, api_key: &str) -> Vec<(&'static str, String)> {
        let mut headers = vec![("anthropic-version", VERSION.to_string())];
        let key = api_key.trim();
        if !key.is_empty() {
            headers.push(("x-api-key", key.to_string()));
            // Gateways are split between the two ways of passing a key.
            if kind == ProviderKind::AnthropicCompatible {
                headers.push(("Authorization", format!("Bearer {key}")));
            }
        }
        headers
    }

    fn body(
        &self,
        _kind: ProviderKind,
        request: &ChatRequest,
        variant: Variant,
        stream: bool,
        max_tokens: Option<u32>,
    ) -> Value {
        let max_tokens = max_tokens.unwrap_or(MAX_TOKENS);
        let mut body = json!({
            "model": request.model,
            "max_tokens": max_tokens,
            "messages": request.messages.iter().map(message).collect::<Vec<_>>(),
            "stream": stream,
        });
        if let Some(system) = &request.system {
            body["system"] = system.clone().into();
        }
        if let Some(thinking) = variant.thinking {
            body["thinking"] = match thinking {
                Thinking::On | Thinking::Adaptive => json!({"type": "adaptive"}),
                Thinking::Off => json!({"type": "disabled"}),
                Thinking::BetweenTools => json!({"type": "between_tools"}),
                // The budget has to stay below the output limit.
                Thinking::Budget(budget) => {
                    json!({"type": "enabled", "budget_tokens": budget.min(max_tokens / 2)})
                }
            };
        }
        if let Some(effort) = variant.effort {
            body["output_config"] = json!({"effort": effort});
        }
        body
    }

    fn answer(&self, body: &Value) -> Result<String, Error> {
        if let Some(reported) = message_of(body) {
            return Err(Error::Service(reported));
        }
        let blocks = body
            .get("content")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::Service(shorten(&body.to_string())))?;
        let text: String = blocks
            .iter()
            .filter(|block| block["type"] == "text")
            .filter_map(|block| block["text"].as_str())
            .collect();
        if text.trim().is_empty() {
            Err(Error::Empty)
        } else {
            Ok(text)
        }
    }

    fn delta(&self, payload: &Value) -> Option<Delta> {
        match payload.get("type").and_then(Value::as_str)? {
            "error" => Some(Delta::Failure(
                message_of(payload).unwrap_or_else(|| shorten(&payload.to_string())),
            )),
            // Thinking may be hidden from the response, so the block's start is the signal.
            "content_block_start" => payload
                .pointer("/content_block/type")
                .and_then(Value::as_str)
                .is_some_and(|kind| kind.contains("thinking"))
                .then_some(Delta::Thinking),
            "content_block_delta" => {
                let delta = payload.get("delta")?;
                match delta.get("type").and_then(Value::as_str)? {
                    "text_delta" => delta
                        .get("text")
                        .and_then(Value::as_str)
                        .filter(|text| !text.is_empty())
                        .map(|text| Delta::Text(text.to_string())),
                    "thinking_delta" => Some(Delta::Thinking),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn models(&self, kind: ProviderKind, body: &Value) -> Vec<ModelInfo> {
        openai::data_models(kind, body)
    }

    fn reasoning_chain(
        &self,
        _kind: ProviderKind,
        level: ReasoningLevel,
        _model: Option<&ModelInfo>,
    ) -> Vec<Variant> {
        match level.effort() {
            Some(effort) => {
                let budget = match level {
                    ReasoningLevel::Low => 1_024,
                    ReasoningLevel::Medium => 4_096,
                    _ => 8_000,
                };
                vec![
                    Variant {
                        effort: Some(effort),
                        thinking: Some(Thinking::Adaptive),
                    },
                    Variant::thinking(Thinking::Budget(budget)),
                ]
            }
            None => vec![
                Variant::thinking(Thinking::Off),
                Variant::thinking(Thinking::BetweenTools),
                Variant::SILENT,
            ],
        }
    }

    fn smaller_output_limit(&self, failure: &str) -> Option<u32> {
        failure.contains("max_tokens").then_some(SMALL_MAX_TOKENS)
    }
}

fn message(message: &Message) -> Value {
    let role = match message.role {
        Role::User => "user",
        Role::Assistant => "assistant",
    };
    let content = match message.parts.as_slice() {
        [Part::Text(text)] => Value::from(text.clone()),
        parts => {
            // Anthropic reads images best when they precede the question about them.
            let images = parts.iter().filter(|part| matches!(part, Part::Image(_)));
            let texts = parts.iter().filter(|part| matches!(part, Part::Text(_)));
            images
                .chain(texts)
                .map(|part| match part {
                    Part::Text(text) => json!({"type": "text", "text": text}),
                    Part::Image(image) => json!({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": image.mime,
                            "data": image.base64(),
                        }
                    }),
                })
                .collect()
        }
    };
    json!({"role": role, "content": content})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Image;

    #[test]
    fn accepts_the_address_with_or_without_the_version() {
        for base in ["https://api.anthropic.com/v1", "https://api.anthropic.com/"] {
            assert_eq!(
                AnthropicWire.chat_url(base),
                "https://api.anthropic.com/v1/messages"
            );
        }
        assert_eq!(
            AnthropicWire.models_url("http://host/anthropic"),
            "http://host/anthropic/v1/models?limit=1000"
        );
    }

    #[test]
    fn a_gateway_gets_the_key_both_ways_and_claude_one_way() {
        let names = |kind| -> Vec<_> {
            AnthropicWire
                .headers(kind, " k ")
                .into_iter()
                .map(|(name, _)| name)
                .collect()
        };
        assert_eq!(
            names(ProviderKind::Claude),
            ["anthropic-version", "x-api-key"]
        );
        assert_eq!(
            names(ProviderKind::AnthropicCompatible),
            ["anthropic-version", "x-api-key", "Authorization"]
        );
    }

    #[test]
    fn a_picture_precedes_the_question_about_it() {
        let request = ChatRequest::user("m", "what is it").with_image(Image::png(vec![0, 0, 0]));
        let body = AnthropicWire.body(ProviderKind::Claude, &request, Variant::SILENT, true, None);
        assert_eq!(body["max_tokens"], MAX_TOKENS);
        assert_eq!(body["messages"][0]["content"][0]["source"]["data"], "AAAA");
        assert_eq!(body["messages"][0]["content"][1]["text"], "what is it");
    }

    #[test]
    fn the_level_reaches_the_request() {
        let request = ChatRequest::user("m", "p");
        let body = |level, index: usize| {
            let chain = AnthropicWire.reasoning_chain(ProviderKind::Claude, level, None);
            AnthropicWire.body(ProviderKind::Claude, &request, chain[index], false, None)
        };
        let on = body(ReasoningLevel::Low, 0);
        assert_eq!(on["thinking"], json!({"type": "adaptive"}));
        assert_eq!(on["output_config"], json!({"effort": "low"}));
        let budget = body(ReasoningLevel::Low, 1);
        assert_eq!(
            budget["thinking"],
            json!({"type": "enabled", "budget_tokens": 1024})
        );
        let off = body(ReasoningLevel::None, 0);
        assert_eq!(off["thinking"], json!({"type": "disabled"}));
        assert!(off.get("output_config").is_none());
        assert_eq!(
            body(ReasoningLevel::None, 1)["thinking"],
            json!({"type": "between_tools"})
        );
    }

    #[test]
    fn a_budget_stays_below_a_small_output_limit() {
        let body = AnthropicWire.body(
            ProviderKind::Claude,
            &ChatRequest::user("m", "p"),
            Variant::thinking(Thinking::Budget(8_000)),
            false,
            Some(SMALL_MAX_TOKENS),
        );
        assert_eq!(body["thinking"]["budget_tokens"], 2_048);
    }

    #[test]
    fn reads_the_text_blocks_of_an_answer() {
        let answer = |json: &str| AnthropicWire.answer(&serde_json::from_str(json).unwrap());
        assert_eq!(
            answer(
                r#"{"type":"message","content":[{"type":"thinking","thinking":"x"},
                    {"type":"text","text":"Hel"},{"type":"text","text":"lo"}]}"#
            ),
            Ok("Hello".into())
        );
        assert_eq!(answer(r#"{"content":[]}"#), Err(Error::Empty));
        assert_eq!(
            answer(
                r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#
            ),
            Err(Error::Service("Overloaded".into()))
        );
    }

    #[test]
    fn reads_the_stream_events() {
        let delta = |json: &str| AnthropicWire.delta(&serde_json::from_str(json).unwrap());
        assert_eq!(
            delta(r#"{"type":"content_block_start","content_block":{"type":"thinking"}}"#),
            Some(Delta::Thinking)
        );
        assert_eq!(
            delta(r#"{"type":"content_block_delta","delta":{"type":"text_delta","text":"Hi"}}"#),
            Some(Delta::Text("Hi".into()))
        );
        assert_eq!(delta(r#"{"type":"message_stop"}"#), None);
        assert_eq!(
            delta(r#"{"type":"error","error":{"message":"Overloaded"}}"#),
            Some(Delta::Failure("Overloaded".into()))
        );
    }
}
