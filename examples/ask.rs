//! A command line check of one service.
//!
//! ```text
//! cargo run --example ask -- <provider> models
//! cargo run --example ask -- <provider> chat <model> <prompt> [none|low|medium|high]
//! cargo run --example ask -- <provider> probe <model> [image]
//! cargo run --example ask -- <provider> json <model> <prompt> [schema]
//! cargo run --example ask -- <provider> tools <model> <prompt> [auto|required|named] [low|medium|high]
//! ```
//!
//! Read from the environment: `AI_BRIDGE_URL` (for an editable address), `AI_BRIDGE_KEY`,
//! and `AI_BRIDGE_PROXY` as `socks5://host:port`, `socks4://…` or `http://…`.

use serde_json::json;

use ai_bridge::{
    AiClient, ChatRequest, Connection, Image, ProviderKind, ProxyConfig, ProxyKind, ReasoningLevel,
    Service, StreamEvent, Tool, ToolChoice,
};

fn proxy_from_env() -> Option<ProxyConfig> {
    let value = std::env::var("AI_BRIDGE_PROXY").ok()?;
    let (scheme, address) = value.split_once("://")?;
    let (host, port) = address.rsplit_once(':')?;
    Some(ProxyConfig {
        kind: ProxyKind::by_id(scheme),
        host: host.into(),
        port: port.parse().ok()?,
    })
}

fn level(name: Option<&str>) -> ReasoningLevel {
    match name {
        Some("low") => ReasoningLevel::Low,
        Some("medium") => ReasoningLevel::Medium,
        Some("high") => ReasoningLevel::High,
        _ => ReasoningLevel::None,
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |index: usize| args.get(index).map(String::as_str);
    let (Some(provider), Some(command)) = (arg(0), arg(1)) else {
        return Err("usage: ask <provider> models|chat|probe|json|tools ...".into());
    };

    let mut service = Service::new(ProviderKind::by_id(provider));
    if let Ok(url) = std::env::var("AI_BRIDGE_URL") {
        if !url.is_empty() {
            service.url = url;
        }
    }
    let key = std::env::var("AI_BRIDGE_KEY").unwrap_or_default();
    let proxy = proxy_from_env();
    let client = AiClient::new();
    let connection = Connection::new(&service)
        .with_key(&key)
        .with_proxy(proxy.as_ref());

    if command == "models" {
        for model in client.list_models(&connection).await? {
            println!("{model:?}");
        }
        return Ok(());
    }

    let model = arg(2).ok_or("a model is required")?;
    // What the list says about the model decides how the request is spelled.
    if let Ok(models) = client.list_models(&connection).await {
        service.models = models;
    }
    let connection = Connection::new(&service)
        .with_key(&key)
        .with_proxy(proxy.as_ref());

    match command {
        "probe" => {
            let picture = (arg(3) == Some("image")).then(Image::probe);
            println!("{:?}", client.probe(&connection, model, picture).await?);
        }
        "chat" => {
            let request = ChatRequest::user(model, arg(3).unwrap_or("Reply with OK."))
                .with_reasoning(level(arg(4)));
            let mut chunks = 0;
            let mut thought = false;
            let answer = client
                .chat(&connection, &request, |event| match event {
                    StreamEvent::Thinking => thought = true,
                    _ => chunks += 1,
                })
                .await?;
            println!("chunks={chunks} thinking={thought} answer={answer}");
        }
        "json" => {
            let request = ChatRequest::user(model, arg(3).unwrap_or("Name the capital of France."))
                .with_temperature(0.2)
                .with_max_tokens(2000);
            let request = if arg(4) == Some("schema") {
                request.with_json_schema(
                    "capital",
                    json!({
                        "type": "object",
                        "properties": {"country": {"type": "string"}, "capital": {"type": "string"}},
                        "required": ["country", "capital"],
                        "additionalProperties": false
                    }),
                )
            } else {
                request.with_json()
            };
            let answer = client.complete(&connection, &request, |_| {}).await?;
            println!("truncated={} answer={}", answer.truncated, answer.text);
        }
        "tools" => {
            let request =
                ChatRequest::user(model, arg(3).unwrap_or("What is the weather in Paris?"))
                    .with_temperature(0.2)
                    .with_max_tokens(2000)
                    .with_reasoning(level(arg(5)))
                    .with_tool(Tool::new(
                        "get_weather",
                        "The current weather of a city",
                        json!({
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"]
                        }),
                    ));
            let first = request.clone().with_tool_choice(match arg(4) {
                Some("required") => ToolChoice::Required,
                Some("named") => ToolChoice::Named("get_weather".into()),
                _ => ToolChoice::Auto,
            });
            let answer = client.complete(&connection, &first, |_| {}).await?;
            println!("calls={:?} text={}", answer.tool_calls, answer.text);
            if answer.tool_calls.is_empty() {
                return Ok(());
            }
            let results: Vec<_> = answer
                .tool_calls
                .iter()
                .map(|call| call.result("21 degrees, light rain"))
                .collect();
            let next = request
                .with_message(answer.message())
                .with_tool_results(results);
            let answer = client.complete(&connection, &next, |_| {}).await?;
            println!("then={}", answer.text);
        }
        _ => return Err("unknown command".into()),
    }
    Ok(())
}
