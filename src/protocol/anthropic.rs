//! The Anthropic Messages API and the gateways that imitate it.

use serde_json::{json, Value};

use super::{
    answer_of, opaque, openai, parse_arguments, trimmed, Collected, Delta, Protocol, Thinking,
    Tuning, Variant, Wire,
};
use crate::diagnosis::{message_of, shorten};
use crate::{
    Answer, ChatRequest, Error, Message, ModelInfo, Part, ProviderKind, ReasoningLevel,
    ResponseFormat, Role, ToolCall, ToolChoice,
};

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
        tuning: &Tuning,
    ) -> Value {
        let max_tokens = request.max_tokens.or(tuning.limit).unwrap_or(MAX_TOKENS);
        let mut body = json!({
            "model": request.model,
            "max_tokens": max_tokens,
            "messages": request.messages.iter().map(message).collect::<Vec<_>>(),
            "stream": stream,
        });
        if let Some(system) = tuning.system(request) {
            body["system"] = system.into();
        }
        if let Some(temperature) = request.temperature {
            if !tuning.without_temperature {
                body["temperature"] = openai::number(temperature);
            }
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
            body["output_config"]["effort"] = effort.into();
        }
        // There is no schema-free JSON mode; the instruction alone asks for it.
        if let ResponseFormat::JsonSchema { schema, .. } = &request.response_format {
            if tuning.json == 0 {
                body["output_config"]["format"] = json!({"type": "json_schema", "schema": schema});
            }
        }
        add_tools(&mut body, request, tuning);
        body
    }

    fn answer(&self, body: &Value) -> Result<Collected, Error> {
        if let Some(reported) = message_of(body) {
            return Err(Error::Service(reported));
        }
        let blocks = body
            .get("content")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::Service(shorten(&body.to_string())))?;
        let text = blocks
            .iter()
            .filter(|block| block["type"] == "text")
            .filter_map(|block| block["text"].as_str())
            .collect();
        Ok(Collected {
            text,
            blocks: blocks
                .iter()
                .enumerate()
                .map(|(index, block)| (index as u64, (block.clone(), String::new())))
                .collect(),
            truncated: body["stop_reason"] == "max_tokens",
            ..Collected::default()
        })
    }

    fn delta(&self, payload: &Value, collected: &mut Collected) -> Option<Delta> {
        let index = payload["index"].as_u64().unwrap_or(0);
        match payload.get("type").and_then(Value::as_str)? {
            "error" => Some(Delta::Failure(
                message_of(payload).unwrap_or_else(|| shorten(&payload.to_string())),
            )),
            "content_block_start" => {
                let block = payload.get("content_block")?;
                collected
                    .blocks
                    .insert(index, (block.clone(), String::new()));
                // Thinking may be hidden from the response, so the block's start is the
                // signal.
                block["type"]
                    .as_str()
                    .is_some_and(|kind| kind.contains("thinking"))
                    .then_some(Delta::Thinking)
            }
            "content_block_delta" => {
                let delta = payload.get("delta")?;
                let kind = delta.get("type").and_then(Value::as_str)?;
                // A gateway may leave the start of a block out.
                let (block, input) = collected.blocks.entry(index).or_insert_with(|| {
                    let block = match kind {
                        "text_delta" => json!({"type": "text", "text": ""}),
                        _ => json!({}),
                    };
                    (block, String::new())
                });
                let piece = |field: &str| delta.get(field).and_then(Value::as_str).unwrap_or("");
                match kind {
                    "text_delta" => {
                        let text = piece("text");
                        append(block, "text", text);
                        collected.text.push_str(text);
                        (!text.is_empty()).then(|| Delta::Text(text.to_string()))
                    }
                    "thinking_delta" => {
                        append(block, "thinking", piece("thinking"));
                        Some(Delta::Thinking)
                    }
                    "signature_delta" => {
                        append(block, "signature", piece("signature"));
                        None
                    }
                    "input_json_delta" => {
                        input.push_str(piece("partial_json"));
                        None
                    }
                    _ => None,
                }
            }
            "message_delta" => {
                if payload
                    .pointer("/delta/stop_reason")
                    .and_then(Value::as_str)
                    == Some("max_tokens")
                {
                    collected.truncated = true;
                }
                None
            }
            _ => None,
        }
    }

    fn finish(&self, _kind: ProviderKind, collected: Collected) -> Answer {
        let mut calls = Vec::new();
        let mut blocks = Vec::new();
        let mut thought = false;
        for (mut block, input) in collected.blocks.into_values() {
            match block["type"].as_str() {
                Some("tool_use") => {
                    if !input.is_empty() {
                        block["input"] = parse_arguments(&input);
                    }
                    let text = |field: &str| block[field].as_str().unwrap_or_default().to_string();
                    calls.push(ToolCall::new(
                        text("id"),
                        text("name"),
                        block["input"].clone(),
                    ));
                    // Only an object is accepted back.
                    if !block["input"].is_object() {
                        block["input"] = json!({});
                    }
                }
                Some("thinking" | "redacted_thinking") => thought = true,
                // Refused when it comes back empty.
                Some("text") if block["text"].as_str().is_none_or(str::is_empty) => continue,
                _ => {}
            }
            blocks.push(block);
        }
        let mut answer = answer_of(collected.text, calls, collected.truncated);
        // Signed thinking is only accepted with the turn exactly as it was.
        if thought {
            answer.opaque = opaque(Protocol::Anthropic, blocks.into());
        }
        answer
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

fn append(block: &mut Value, field: &str, piece: &str) {
    match &mut block[field] {
        Value::String(text) => text.push_str(piece),
        other => *other = piece.into(),
    }
}

fn add_tools(body: &mut Value, request: &ChatRequest, tuning: &Tuning) {
    if request.tools.is_empty() {
        return;
    }
    let only = match &request.tool_choice {
        ToolChoice::Named(name) if tuning.choice == Tuning::CHOICE_ONLY_TOOL => Some(name),
        _ => None,
    };
    body["tools"] = request
        .tools
        .iter()
        .filter(|tool| only.is_none_or(|name| *name == tool.name))
        .map(|tool| {
            json!({
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.parameters,
            })
        })
        .collect();
    let choice = match &request.tool_choice {
        _ if tuning.choice == Tuning::CHOICE_IN_WORDS => return,
        ToolChoice::Auto => return,
        ToolChoice::None => json!({"type": "none"}),
        ToolChoice::Required => json!({"type": "any"}),
        ToolChoice::Named(_) if only.is_some() => json!({"type": "any"}),
        ToolChoice::Named(name) => json!({"type": "tool", "name": name}),
    };
    body["tool_choice"] = choice;
}

fn message(message: &Message) -> Value {
    let role = match message.role {
        Role::User => "user",
        Role::Assistant => "assistant",
    };
    // A turn kept as it was sent stands for all of its parts.
    let kept = message.parts.iter().find_map(|part| match part {
        Part::Opaque(opaque) if opaque.protocol == Protocol::Anthropic => Some(&opaque.data),
        _ => None,
    });
    if let Some(blocks) = kept {
        return json!({"role": role, "content": blocks});
    }
    let content = match message.parts.as_slice() {
        [Part::Text(text)] => Value::from(text.clone()),
        parts => {
            // Results must open their message, and images read best ahead of the question
            // about them.
            let rank = |part: &&Part| match part {
                Part::ToolResult(_) => 0,
                Part::Image(_) => 1,
                Part::Text(_) => 2,
                _ => 3,
            };
            let mut parts: Vec<&Part> = parts.iter().collect();
            parts.sort_by_key(rank);
            parts
                .into_iter()
                .filter_map(|part| match part {
                    Part::Text(text) => Some(json!({"type": "text", "text": text})),
                    Part::Image(image) => Some(json!({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": image.mime,
                            "data": image.base64(),
                        }
                    })),
                    Part::ToolCall(call) => Some(json!({
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.name,
                        "input": if call.arguments.is_object() {
                            call.arguments.clone()
                        } else {
                            json!({})
                        },
                    })),
                    Part::ToolResult(result) => Some(json!({
                        "type": "tool_result",
                        "tool_use_id": result.call_id,
                        "content": result.content,
                        "is_error": result.is_error,
                    })),
                    Part::Opaque(_) => None,
                })
                .collect()
        }
    };
    json!({"role": role, "content": content})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Image, Tool};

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
    fn a_gateway_gets_the_key_both_ways_and_anthropic_one_way() {
        let names = |kind| -> Vec<_> {
            AnthropicWire
                .headers(kind, " k ")
                .into_iter()
                .map(|(name, _)| name)
                .collect()
        };
        assert_eq!(
            names(ProviderKind::Anthropic),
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
        let body = AnthropicWire.body(
            ProviderKind::Anthropic,
            &request,
            Variant::SILENT,
            true,
            &Tuning::default(),
        );
        assert_eq!(body["max_tokens"], MAX_TOKENS);
        assert_eq!(body["messages"][0]["content"][0]["source"]["data"], "AAAA");
        assert_eq!(body["messages"][0]["content"][1]["text"], "what is it");
    }

    #[test]
    fn the_level_reaches_the_request() {
        let request = ChatRequest::user("m", "p");
        let body = |level, index: usize| {
            let chain = AnthropicWire.reasoning_chain(ProviderKind::Anthropic, level, None);
            AnthropicWire.body(
                ProviderKind::Anthropic,
                &request,
                chain[index],
                false,
                &Tuning::default(),
            )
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
            ProviderKind::Anthropic,
            &ChatRequest::user("m", "p").with_max_tokens(SMALL_MAX_TOKENS),
            Variant::thinking(Thinking::Budget(8_000)),
            false,
            &Tuning::default(),
        );
        assert_eq!(body["thinking"]["budget_tokens"], 2_048);
    }

    #[test]
    fn reads_the_text_blocks_of_an_answer() {
        let answer = |json: &str| {
            AnthropicWire
                .answer(&serde_json::from_str(json).unwrap())
                .map(|collected| collected.text)
        };
        assert_eq!(
            answer(
                r#"{"type":"message","content":[{"type":"thinking","thinking":"x"},
                    {"type":"text","text":"Hel"},{"type":"text","text":"lo"}]}"#
            ),
            Ok("Hello".into())
        );
        assert_eq!(answer(r#"{"content":[]}"#), Ok(String::new()));
        assert_eq!(
            answer(
                r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#
            ),
            Err(Error::Service("Overloaded".into()))
        );
    }

    #[test]
    fn reads_the_stream_events() {
        let delta = |json: &str| {
            AnthropicWire.delta(
                &serde_json::from_str(json).unwrap(),
                &mut Collected::default(),
            )
        };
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

    #[test]
    fn a_streamed_turn_with_a_call_goes_back_as_it_was() {
        let mut collected = Collected::default();
        for event in [
            json!({"type": "content_block_start", "index": 0,
                "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
            json!({"type": "content_block_delta", "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "hm"}}),
            json!({"type": "content_block_delta", "index": 0,
                "delta": {"type": "signature_delta", "signature": "sig"}}),
            json!({"type": "content_block_start", "index": 1,
                "content_block": {"type": "text", "text": ""}}),
            json!({"type": "content_block_start", "index": 2,
                "content_block": {"type": "tool_use", "id": "a", "name": "f", "input": {}}}),
            json!({"type": "content_block_delta", "index": 2,
                "delta": {"type": "input_json_delta", "partial_json": "{\"x\":"}}),
            json!({"type": "content_block_delta", "index": 2,
                "delta": {"type": "input_json_delta", "partial_json": "1}"}}),
            json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"}}),
        ] {
            AnthropicWire.delta(&event, &mut collected);
        }
        let answer = AnthropicWire.finish(ProviderKind::Anthropic, collected);
        assert!(!answer.truncated);
        assert_eq!(answer.tool_calls[0].arguments, json!({"x": 1}));

        let request = ChatRequest::user("m", "p")
            .with_message(answer.message())
            .with_tool_results([answer.tool_calls[0].result("done")]);
        let body = AnthropicWire.body(
            ProviderKind::Anthropic,
            &request,
            Variant::SILENT,
            false,
            &Tuning::default(),
        );
        assert_eq!(
            body["messages"][1]["content"],
            json!([
                {"type": "thinking", "thinking": "hm", "signature": "sig"},
                {"type": "tool_use", "id": "a", "name": "f", "input": {"x": 1}},
            ])
        );
        assert_eq!(
            body["messages"][2]["content"],
            json!([{"type": "tool_result", "tool_use_id": "a", "content": "done",
                "is_error": false}])
        );
    }

    #[test]
    fn spells_the_format_beside_the_effort_and_the_tools() {
        let request = ChatRequest::user("m", "p")
            .with_json_schema("answer", json!({"type": "object"}))
            .with_tool(Tool::new("f", "does", json!({"type": "object"})))
            .with_tool_choice(ToolChoice::Required);
        let chain =
            AnthropicWire.reasoning_chain(ProviderKind::Anthropic, ReasoningLevel::Low, None);
        let spell = |tuning: &Tuning| {
            AnthropicWire.body(ProviderKind::Anthropic, &request, chain[0], false, tuning)
        };
        let mut tuning = Tuning::default();
        let body = spell(&tuning);
        assert_eq!(body["output_config"]["effort"], "low");
        assert_eq!(body["output_config"]["format"]["type"], "json_schema");
        assert_eq!(body["tools"][0]["input_schema"]["type"], "object");
        assert_eq!(body["tool_choice"], json!({"type": "any"}));

        assert!(tuning.adjust(
            &AnthropicWire,
            &request,
            "tool_choice: type \"tool\" and \"any\" are not supported for this model."
        ));
        let body = spell(&tuning);
        assert!(body.get("tool_choice").is_none());
        assert!(body["system"]
            .as_str()
            .is_some_and(|system| system.contains("calling one of the tools")));
    }
}
