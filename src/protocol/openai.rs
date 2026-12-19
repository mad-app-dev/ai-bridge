use serde_json::{json, Map, Value};

use super::{
    answer_of, bearer, opaque, trimmed, Collected, Delta, Dialect, PendingCall, Protocol, Thinking,
    Tuning, Variant, Wire,
};
use crate::diagnosis::{message_of, shorten};
use crate::model::sort_models;
use crate::{
    known_models, Answer, ChatRequest, Error, Message, ModelInfo, Part, ProviderKind,
    ReasoningLevel, ResponseFormat, Role, ToolChoice,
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
        tuning: &Tuning,
    ) -> Value {
        let mut messages: Vec<Value> = tuning
            .system(request)
            .iter()
            .map(|system| json!({"role": "system", "content": system}))
            .collect();
        for message in &request.messages {
            push_message(&mut messages, message);
        }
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
        if let Some(temperature) = request.temperature {
            if !tuning.without_temperature {
                body["temperature"] = number(temperature);
            }
        }
        if let Some(limit) = request.max_tokens.or(tuning.limit) {
            let field = if tuning.completion_tokens {
                "max_completion_tokens"
            } else {
                "max_tokens"
            };
            body[field] = limit.into();
        }
        if let Some(format) = response_format(request, tuning) {
            body["response_format"] = format;
        }
        add_tools(&mut body, request, tuning);
        body
    }

    fn answer(&self, body: &Value) -> Result<Collected, Error> {
        if let Some(reported) = message_of(body) {
            return Err(Error::Service(reported));
        }
        let choices = match body.get("choices") {
            Some(choices) => choices
                .as_array()
                .ok_or_else(|| Error::Service(shorten(&body.to_string())))?,
            None => return Err(Error::Empty),
        };
        let choice = choices.first().ok_or(Error::Empty)?;
        let mut collected = Collected {
            truncated: choice["finish_reason"] == "length",
            ..Collected::default()
        };
        if let Some(message) = choice.get("message") {
            collect(message, &mut collected);
        }
        Ok(collected)
    }

    fn delta(&self, payload: &Value, collected: &mut Collected) -> Option<Delta> {
        if let Some(reported) = message_of(payload) {
            return Some(Delta::Failure(reported));
        }
        let choice = payload.pointer("/choices/0")?;
        if choice["finish_reason"] == "length" {
            collected.truncated = true;
        }
        let delta = choice.get("delta")?;
        let before = collected.text.len();
        let thinking = collect(delta, collected);
        if collected.text.len() > before {
            return Some(Delta::Text(collected.text[before..].to_string()));
        }
        thinking.then_some(Delta::Thinking)
    }

    fn finish(&self, kind: ProviderKind, collected: Collected) -> Answer {
        let calls: Vec<_> = collected
            .calls
            .into_iter()
            .enumerate()
            .map(|(position, call)| call.finish(position))
            .collect();
        // DeepSeek refuses the next turn of a tool call unless the thinking comes back.
        let keep = kind.dialect() == Dialect::ThinkingObject
            && !calls.is_empty()
            && !collected.reasoning.is_empty();
        let mut answer = answer_of(collected.text, calls, collected.truncated);
        if keep {
            answer.opaque = opaque(
                Protocol::OpenAi,
                json!({"reasoning_content": collected.reasoning}),
            );
        }
        answer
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

/// Reads a `message` or a streamed `delta`, which have the same shape. Returns whether it
/// held thinking.
fn collect(message: &Value, collected: &mut Collected) -> bool {
    if let Some(content) = message.get("content").and_then(Value::as_str) {
        collected.text.push_str(content);
    }
    let calls = message.get("tool_calls").and_then(Value::as_array);
    for call in calls.into_iter().flatten() {
        collect_call(call, collected);
    }
    // Reasoning models put their thinking in a field with no agreed name.
    let mut thinking = false;
    if let Some(piece) = ["reasoning_content", "reasoning"]
        .iter()
        .filter_map(|field| message.get(*field).and_then(Value::as_str))
        .find(|piece| !piece.is_empty())
    {
        collected.reasoning.push_str(piece);
        thinking = true;
    }
    thinking
}

/// A call arrives whole or in pieces that share an index. Not every service numbers them;
/// a new id then starts the next call.
fn collect_call(call: &Value, collected: &mut Collected) {
    fn text(value: Option<&Value>) -> &str {
        value.and_then(Value::as_str).unwrap_or_default()
    }
    let id = text(call.get("id"));
    let index = match call.get("index").and_then(Value::as_u64) {
        Some(index) => index,
        None => match collected.calls.last() {
            Some(last) if id.is_empty() || id == last.id => last.index,
            Some(last) => last.index + 1,
            None => 0,
        },
    };
    let position = match collected.calls.iter().position(|call| call.index == index) {
        Some(position) => position,
        None => {
            collected.calls.push(PendingCall {
                index,
                ..PendingCall::default()
            });
            collected.calls.len() - 1
        }
    };
    let pending = &mut collected.calls[position];
    if !id.is_empty() {
        pending.id = id.to_string();
    }
    let name = text(call.pointer("/function/name"));
    if !name.is_empty() {
        pending.name = name.to_string();
    }
    match call.pointer("/function/arguments") {
        Some(Value::String(piece)) => pending.arguments.push_str(piece),
        // Some gateways send the object itself.
        Some(whole @ Value::Object(_)) => pending.arguments = whole.to_string(),
        _ => {}
    }
    if let Some(extra) = call.get("extra_content") {
        pending.extra = Some(extra.clone());
    }
}

/// An `f32` as the number its caller wrote, not as its nearest `f64`.
pub(super) fn number(value: f32) -> Value {
    value
        .to_string()
        .parse::<f64>()
        .map_or(Value::Null, Value::from)
}

fn response_format(request: &ChatRequest, tuning: &Tuning) -> Option<Value> {
    let object = || json!({"type": "json_object"});
    match (&request.response_format, tuning.json) {
        (ResponseFormat::Text, _) => None,
        (ResponseFormat::Json, 0) => Some(object()),
        (ResponseFormat::JsonSchema { name, schema }, 0) => Some(json!({
            "type": "json_schema",
            "json_schema": {"name": name, "strict": true, "schema": schema},
        })),
        (ResponseFormat::JsonSchema { .. }, 1) => Some(object()),
        _ => None,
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
            json!({"type": "function", "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            }})
        })
        .collect();
    let choice = match &request.tool_choice {
        _ if tuning.choice == Tuning::CHOICE_IN_WORDS => return,
        ToolChoice::Auto => return,
        ToolChoice::None => json!("none"),
        ToolChoice::Required => json!("required"),
        ToolChoice::Named(_) if only.is_some() => json!("required"),
        ToolChoice::Named(name) => json!({"type": "function", "function": {"name": name}}),
    };
    body["tool_choice"] = choice;
}

/// Adds one message of the conversation; the results of tools become messages of their own.
///
/// A plain prompt stays a string: a gateway that has never seen the list form keeps
/// answering the requests it always did.
fn push_message(messages: &mut Vec<Value>, message: &Message) {
    let role = match message.role {
        Role::User => "user",
        Role::Assistant => "assistant",
    };
    let mut content = Vec::new();
    let mut calls = Vec::new();
    let mut carried = None;
    for part in &message.parts {
        match part {
            Part::Text(text) => content.push(json!({"type": "text", "text": text})),
            Part::Image(image) => {
                content.push(json!({"type": "image_url", "image_url": {"url": image.data_url()}}))
            }
            Part::ToolCall(call) => {
                let arguments = match &call.arguments {
                    Value::String(raw) => raw.clone(),
                    value => value.to_string(),
                };
                let mut entry = json!({
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": arguments},
                });
                if let Some(extra) = &call.extra {
                    entry["extra_content"] = extra.clone();
                }
                calls.push(entry);
            }
            Part::ToolResult(result) => {
                // There is no flag for a failure, so the text has to say it.
                let text = if result.is_error {
                    format!("Error: {}", result.content)
                } else {
                    result.content.clone()
                };
                messages
                    .push(json!({"role": "tool", "tool_call_id": result.call_id, "content": text}));
            }
            Part::Opaque(opaque) if opaque.protocol == Protocol::OpenAi => {
                carried = opaque.data.as_object();
            }
            Part::Opaque(_) => {}
        }
    }
    if content.is_empty() && calls.is_empty() {
        return;
    }
    let content = match message.parts.as_slice() {
        [Part::Text(text)] => Value::from(text.clone()),
        _ if content.is_empty() => Value::Null,
        // An assistant turn is text; the list form is for what a user shows.
        _ if message.role == Role::Assistant => content
            .iter()
            .filter_map(|part| part["text"].as_str())
            .collect::<String>()
            .into(),
        _ => content.into(),
    };
    let mut entry = json!({"role": role, "content": content});
    if !calls.is_empty() {
        entry["tool_calls"] = calls.into();
    }
    for (field, value) in carried.into_iter().flatten() {
        entry[field] = value.clone();
    }
    messages.push(entry);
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
    use crate::{Image, Tool};

    fn body(kind: ProviderKind, request: &ChatRequest, variant: Variant) -> Value {
        OpenAiWire.body(kind, request, variant, false, &Tuning::default())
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
        let delta = |json: &str| {
            OpenAiWire.delta(
                &serde_json::from_str(json).unwrap(),
                &mut Collected::default(),
            )
        };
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
    fn puts_a_call_together_from_its_pieces() {
        let mut collected = Collected::default();
        for piece in [
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"f","arguments":""}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"x\":"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]}}]}"#,
            // Unnumbered and whole, as some services send it.
            r#"{"choices":[{"delta":{"tool_calls":[{"id":"b","function":{"name":"g","arguments":"oops"},"extra_content":{"sig":"s"}}]},"finish_reason":"length"}]}"#,
        ] {
            OpenAiWire.delta(&serde_json::from_str(piece).unwrap(), &mut collected);
        }
        let answer = OpenAiWire.finish(ProviderKind::Gemini, collected);
        assert!(answer.truncated);
        let [first, second] = answer.tool_calls.as_slice() else {
            panic!("{answer:?}");
        };
        assert_eq!((first.id.as_str(), first.name.as_str()), ("a", "f"));
        assert_eq!(first.arguments, json!({"x": 1}));
        assert_eq!(second.arguments, json!("oops"));

        // Sent back with the signature, and the results as messages of their own.
        let request = ChatRequest::user("m", "p")
            .with_message(answer.message())
            .with_tool_results([first.result("one"), second.failure("no")]);
        let messages = &body(ProviderKind::Gemini, &request, Variant::SILENT)["messages"];
        assert_eq!(messages[1]["content"], Value::Null);
        assert_eq!(
            messages[1]["tool_calls"][0]["function"]["arguments"],
            "{\"x\":1}"
        );
        assert_eq!(
            messages[1]["tool_calls"][1]["function"]["arguments"],
            "oops"
        );
        assert_eq!(messages[1]["tool_calls"][1]["extra_content"]["sig"], "s");
        assert_eq!(
            messages[2],
            json!({"role": "tool", "tool_call_id": "a", "content": "one"})
        );
        assert_eq!(messages[3]["content"], "Error: no");
        assert_eq!(messages.as_array().map(Vec::len), Some(4));
    }

    #[test]
    fn deepseek_gets_its_thinking_back_with_a_call() {
        let body_of = json!({"choices":[{"message":{"content":null,"reasoning_content":"hm",
            "tool_calls":[{"id":"a","function":{"name":"f","arguments":"{}"}}]}}]});
        let turn = |kind| {
            let collected = OpenAiWire.answer(&body_of).unwrap();
            let request = ChatRequest::user("m", "p")
                .with_message(OpenAiWire.finish(kind, collected).message());
            body(kind, &request, Variant::SILENT)["messages"][1].clone()
        };
        assert_eq!(turn(ProviderKind::DeepSeek)["reasoning_content"], "hm");
        assert!(turn(ProviderKind::Groq).get("reasoning_content").is_none());
    }

    #[test]
    fn spells_the_settings_and_the_tools() {
        let request = ChatRequest::user("m", "p")
            .with_temperature(0.2)
            .with_max_tokens(100)
            .with_json_schema("answer", json!({"type": "object"}))
            .with_tool(Tool::new("f", "does", json!({"type": "object"})))
            .with_tool_choice(ToolChoice::Named("f".into()));
        let spelled = body(ProviderKind::OpenAi, &request, Variant::SILENT);
        assert_eq!(spelled["temperature"].to_string(), "0.2");
        assert_eq!(spelled["max_tokens"], 100);
        assert_eq!(spelled["response_format"]["json_schema"]["strict"], true);
        assert_eq!(spelled["tools"][0]["function"]["name"], "f");
        assert_eq!(spelled["tool_choice"]["function"]["name"], "f");
        assert_eq!(spelled["messages"][0]["role"], "system");

        let mut tuning = Tuning::default();
        for refusal in [
            "Unsupported value: 'temperature' does not support 0.2 with this model.",
            "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead.",
            "Invalid tool_choice type: 'object'.",
            "'response_format.type' of json_schema is not available",
        ] {
            assert!(tuning.adjust(&OpenAiWire, &request, refusal), "{refusal}");
        }
        let respelled = OpenAiWire.body(
            ProviderKind::OpenAi,
            &request,
            Variant::SILENT,
            false,
            &tuning,
        );
        assert!(respelled.get("temperature").is_none() && respelled.get("max_tokens").is_none());
        assert_eq!(respelled["max_completion_tokens"], 100);
        assert_eq!(respelled["tool_choice"], "required");
        assert_eq!(respelled["response_format"], json!({"type": "json_object"}));
        assert!(!tuning.adjust(&OpenAiWire, &request, "temperature must be at most 2"));
        assert!(!tuning.adjust(&OpenAiWire, &request, "Rate limit exceeded."));
    }

    #[test]
    fn reads_the_answer_and_reports_an_empty_one() {
        let answer = |json: &str| {
            OpenAiWire
                .answer(&serde_json::from_str(json).unwrap())
                .map(|collected| collected.text.trim().to_string())
        };
        assert_eq!(
            answer(r#"{"choices":[{"message":{"content":"Hello"}}]}"#),
            Ok("Hello".into())
        );
        assert_eq!(answer(r#"{"choices":[]}"#), Err(Error::Empty));
        assert_eq!(answer(r#"{}"#), Err(Error::Empty));
        // Nothing in them; the client reports these as empty.
        for empty in [
            r#"{"choices":[{"message":{"content":"  "}}]}"#,
            r#"{"choices":[{"message":{"content":null}}]}"#,
        ] {
            assert_eq!(answer(empty), Ok(String::new()), "{empty}");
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
