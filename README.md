# ai-bridge

One Rust client for several AI protocols and the services that speak them.

## Protocols

| Protocol | Endpoints |
|---|---|
| OpenAI compatible | `POST /chat/completions`, `GET /models` |
| Anthropic compatible | `POST /v1/messages`, `GET /v1/models` |
| LM Studio native | `POST /api/v1/chat`, `GET /api/v1/models` |

## Services

Every address can be changed; the one in the table is the default.

| id | Protocol | Default address |
|---|---|---|
| `llm7` | OpenAI | `https://api.llm7.io/v1` |
| `openai` | OpenAI | `https://api.openai.com/v1` |
| `deepseek` | OpenAI | `https://api.deepseek.com` |
| `groq` | OpenAI | `https://api.groq.com/openai/v1` |
| `qwen` | OpenAI | `https://dashscope-intl.aliyuncs.com/compatible-mode/v1` |
| `gemini` | OpenAI | `https://generativelanguage.googleapis.com/v1beta/openai` |
| `anthropic` | Anthropic | `https://api.anthropic.com/v1` |
| `lmstudio` | LM Studio | `http://localhost:1234` |
| `openai-compatible` | OpenAI | `http://localhost:1234/v1` |
| `anthropic-compatible` | Anthropic | `http://localhost:1234` |

## Features

- streaming answers, with a separate signal while the model is thinking;
- images beside the text;
- reasoning levels, translated into what each service and model understands, with a
  fallback when a spelling is refused;
- temperature and an output limit, with truncated answers marked;
- JSON answers, free form or following a schema;
- tool calls, including the multi turn loop;
- model lists with capabilities, and a probe that asks a model what it can do;
- SOCKS5, SOCKS4 and HTTP proxies, chosen per service;
- typed errors that tell a bad key from a block, a dead proxy from a dead service.

Requests run on [tokio](https://tokio.rs) and are cancelled by dropping their future.

### Settings a model refuses

Services differ in what they accept, so a refused setting is respelled or left out and the
request is sent again:

- `temperature` is dropped for models that do not take it;
- `max_tokens` becomes `max_completion_tokens` where that is asked for;
- a forced tool call is asked for in words where the model cannot be forced, so check that
  `tool_calls` is not empty;
- a response format the service lacks is replaced by an instruction. A successful JSON
  answer is still valid JSON (`Error::NotJson` otherwise), but the schema is only enforced
  by services that support schemas.

LM Studio's native API has neither tools nor response formats; requests that need them go
to the OpenAI compatible endpoint of the same server.

## Usage

```toml
[dependencies]
ai-bridge = { git = "https://github.com/mad-app-dev/ai-bridge" }
```

```rust,ignore
use ai_bridge::{AiClient, ChatRequest, Connection, ProviderKind, Service, StreamEvent};

let mut service = Service::new(ProviderKind::DeepSeek);
service.model = "deepseek-v4-pro".into();
let answer = AiClient::new()
    .chat(
        &Connection::new(&service).with_key(&key),
        &ChatRequest::user(&service.model, "Say hello"),
        |event| {
            if let StreamEvent::Chunk(piece) = event {
                print!("{piece}");
            }
        },
    )
    .await?;
```

### JSON

```rust,ignore
let request = ChatRequest::user(&service.model, "Name the capital of France.")
    .with_temperature(0.2)
    .with_max_tokens(500)
    .with_json_schema("capital", serde_json::json!({
        "type": "object",
        "properties": {"capital": {"type": "string"}},
        "required": ["capital"],
        "additionalProperties": false
    }));
let json = client.chat(&connection, &request, |_| {}).await?;
```

`with_json()` asks for any JSON object.

### Tools

`complete` returns the calls beside the text; run them and send the results back:

```rust,ignore
let mut request = ChatRequest::user(&service.model, "What is the weather in Paris?")
    .with_tool(Tool::new(
        "get_weather",
        "The current weather of a city",
        serde_json::json!({
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }),
    ));
loop {
    let answer = client.complete(&connection, &request, |_| {}).await?;
    if answer.tool_calls.is_empty() {
        break println!("{}", answer.text);
    }
    let results: Vec<_> = answer
        .tool_calls
        .iter()
        .map(|call| call.result(run(&call.name, &call.arguments)))
        .collect();
    request = request.with_message(answer.message()).with_tool_results(results);
}
```

Limit the number of rounds in real code. `answer.message()` also carries what a service
wants to see again, such as signed thinking.

A command line check of any service lives in [`examples/ask.rs`](examples/ask.rs).

## Android

Certificates of `https` services are checked by the system, which Rust reaches through the
JVM. Before the first such request, hand the crate the application context once, for
example from the first native call of the app:

```rust,ignore
ai_bridge::android::init_with_env(&mut env, context)?;
```

`ai_bridge::android::jni` is the version of the JNI bindings this call takes. Until it is
made, requests to `https` addresses fail with `Error::NotInitialized`; plain `http`, such as
LM Studio on the local network, works without it.

The app also needs the small Kotlin part of
[rustls-platform-verifier](https://github.com/rustls/rustls-platform-verifier#android):
add its Maven repository and the `rustls:rustls-platform-verifier` dependency to the Gradle
build as its readme describes, and keep its classes from being removed by R8.

## Development

```sh
cargo fmt --all
cargo clippy --all-targets -- -D warnings
cargo test
```

The tests open no connection outside the loopback interface and need no keys.

## License

Licensed under either of the [Apache License, Version 2.0](LICENSE-APACHE) or the
[MIT license](LICENSE-MIT), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for
inclusion in this work by you, as defined in the Apache-2.0 license, shall be dual
licensed as above, without any additional terms or conditions.
