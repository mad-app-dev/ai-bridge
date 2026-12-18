# ai-bridge

One Rust client for several AI protocols and the services that speak them.

## Protocols

| Protocol | Endpoints |
|---|---|
| OpenAI compatible | `POST /chat/completions`, `GET /models` |
| Anthropic compatible | `POST /v1/messages`, `GET /v1/models` |
| LM Studio native | `POST /api/v1/chat`, `GET /api/v1/models` |

## Services

| id | Protocol | Address |
|---|---|---|
| `llm7` | OpenAI | fixed |
| `openai` | OpenAI | editable |
| `deepseek`, `groq`, `qwen`, `gemini` | OpenAI | fixed |
| `claude` | Anthropic | fixed |
| `lmstudio` | LM Studio | editable |
| `openai-compatible` | OpenAI | editable |
| `anthropic-compatible` | Anthropic | editable |

## Features

- streaming answers, with a separate signal while the model is thinking;
- images beside the text;
- reasoning levels, translated into what each service and model understands, with a
  fallback when a spelling is refused;
- model lists with capabilities, and a probe that asks a model what it can do;
- SOCKS5, SOCKS4 and HTTP proxies, chosen per service;
- typed errors that tell a bad key from a block, a dead proxy from a dead service.

Requests run on [tokio](https://tokio.rs) and are cancelled by dropping their future.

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

A command line check of any service lives in [`examples/ask.rs`](examples/ask.rs).

## Development

```sh
cargo fmt --all
cargo clippy --all-targets -- -D warnings
cargo test
```

The tests open no connection outside the loopback interface and need no keys.
