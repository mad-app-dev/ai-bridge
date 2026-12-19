//! The client against a scripted server on the loopback interface.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use ai_bridge::{
    AiClient, ChatRequest, Connection, Error, ProviderKind, ProxyConfig, ProxyKind, ReasoningLevel,
    Service, StreamEvent, Timeouts, Tool,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

struct Server {
    url: String,
    /// Every request as received: head and body.
    requests: Arc<Mutex<Vec<String>>>,
}

/// Answers the n-th connection with the n-th (status, content type, body).
async fn serve(script: Vec<(u16, &'static str, String)>) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let requests = Arc::new(Mutex::new(Vec::new()));
    let seen = requests.clone();
    tokio::spawn(async move {
        for (status, content_type, body) in script {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut buffer = [0u8; 4096];
            loop {
                let read = socket.read(&mut buffer).await.unwrap();
                request.extend_from_slice(&buffer[..read]);
                let text = String::from_utf8_lossy(&request);
                if let Some(end) = text.find("\r\n\r\n") {
                    let length = text[..end]
                        .lines()
                        .find_map(|line| {
                            line.to_lowercase()
                                .strip_prefix("content-length:")
                                .map(str::to_string)
                        })
                        .map_or(0, |value| value.trim().parse::<usize>().unwrap());
                    if request.len() >= end + 4 + length {
                        break;
                    }
                }
                if read == 0 {
                    break;
                }
            }
            seen.lock()
                .unwrap()
                .push(String::from_utf8_lossy(&request).into_owned());
            let head = format!(
                "HTTP/1.1 {status} X\r\nContent-Type: {content_type}\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            socket.write_all(head.as_bytes()).await.unwrap();
            socket.write_all(body.as_bytes()).await.unwrap();
            socket.shutdown().await.ok();
        }
    });
    Server { url, requests }
}

fn service(kind: ProviderKind, url: &str) -> Service {
    Service {
        url: url.into(),
        proxy_enabled: false,
        ..Service::new(kind)
    }
}

fn sse(lines: &[&str]) -> String {
    lines
        .iter()
        .map(|line| format!("data: {line}\n\n"))
        .collect()
}

async fn ask(
    client: &AiClient,
    service: &Service,
    request: ChatRequest,
) -> (Result<String, Error>, Vec<StreamEvent>) {
    let mut events = Vec::new();
    let answer = client
        .chat(
            &Connection::new(service).with_key("secret"),
            &request,
            |e| events.push(e),
        )
        .await;
    (answer, events)
}

#[tokio::test]
async fn streams_the_thinking_once_and_then_the_answer() {
    let body = sse(&[
        r#"{"choices":[{"delta":{"reasoning":"a"}}]}"#,
        r#"{"choices":[{"delta":{"reasoning":"b"}}]}"#,
        r#"{"choices":[{"delta":{"content":"Hel"}}]}"#,
        r#"{"choices":[{"delta":{"content":"lo"}}]}"#,
        "[DONE]",
    ]);
    let server = serve(vec![(200, "text/event-stream", body)]).await;
    let service = service(ProviderKind::OpenAiCompatible, &server.url);

    let (answer, events) = ask(&AiClient::new(), &service, ChatRequest::user("m", "p")).await;

    assert_eq!(answer.as_deref(), Ok("Hello"));
    assert_eq!(
        events,
        [
            StreamEvent::Thinking,
            StreamEvent::Chunk("Hel".into()),
            StreamEvent::Chunk("lo".into())
        ]
    );
    let request = server.requests.lock().unwrap()[0].clone();
    assert!(request.starts_with("POST /chat/completions "), "{request}");
    assert!(request
        .to_lowercase()
        .contains("authorization: bearer secret"));
}

#[tokio::test]
async fn walks_down_the_chain_and_remembers_how_far() {
    let refusal = r#"{"error":{"message":"reasoning_effort: unsupported value"}}"#;
    let answer = r#"{"choices":[{"message":{"content":"ok"}}]}"#;
    let json = "application/json";
    let server = serve(vec![
        (400, json, refusal.into()),
        (400, json, refusal.into()),
        (200, json, answer.into()),
        (200, json, answer.into()),
    ])
    .await;
    let service = service(ProviderKind::OpenAiCompatible, &server.url);
    let client = AiClient::new();
    let request = ChatRequest::user("m", "p").with_stream(false);

    for _ in 0..2 {
        let (result, _) = ask(&client, &service, request.clone()).await;
        assert_eq!(result.as_deref(), Ok("ok"));
    }

    let requests = server.requests.lock().unwrap();
    let efforts: Vec<bool> = requests
        .iter()
        .map(|request| request.contains("reasoning_effort"))
        .collect();
    // none, minimal, silent - and the second question starts where the first ended.
    assert_eq!(efforts, [true, true, false, false]);
}

#[tokio::test]
async fn a_request_that_asked_to_reason_has_no_fallback() {
    let refusal = r#"{"error":{"message":"This model does not support reasoning."}}"#;
    let server = serve(vec![(400, "application/json", refusal.into())]).await;
    let service = service(ProviderKind::OpenAiCompatible, &server.url);
    let request = ChatRequest::user("m", "p").with_reasoning(ReasoningLevel::High);

    let (result, _) = ask(&AiClient::new(), &service, request).await;

    assert!(matches!(result, Err(Error::NoReasoning(_))), "{result:?}");
}

#[tokio::test]
async fn an_error_inside_the_stream_is_reported() {
    let body = sse(&[r#"{"type":"error","error":{"message":"Overloaded"}}"#]);
    let server = serve(vec![(200, "text/event-stream", body)]).await;
    let service = service(ProviderKind::AnthropicCompatible, &server.url);

    let (result, _) = ask(&AiClient::new(), &service, ChatRequest::user("m", "p")).await;

    assert_eq!(result, Err(Error::Service("Overloaded".into())));
    let request = server.requests.lock().unwrap()[0].clone();
    assert!(request.starts_with("POST /v1/messages "), "{request}");
}

#[tokio::test]
async fn retries_with_a_smaller_output_limit() {
    let too_big = r#"{"type":"error","error":{"message":"max_tokens: 16000 > 4096"}}"#;
    let answer = r#"{"content":[{"type":"text","text":"ok"}]}"#;
    let server = serve(vec![
        (400, "application/json", too_big.into()),
        (200, "application/json", answer.into()),
    ])
    .await;
    let service = service(ProviderKind::AnthropicCompatible, &server.url);
    let request = ChatRequest::user("m", "p").with_stream(false);

    let (result, _) = ask(&AiClient::new(), &service, request).await;

    assert_eq!(result.as_deref(), Ok("ok"));
    let requests = server.requests.lock().unwrap();
    assert!(requests[0].contains("\"max_tokens\":16000"));
    assert!(requests[1].contains("\"max_tokens\":4096"));
}

#[tokio::test]
async fn lists_the_models_of_lm_studio() {
    let body = r#"{"models":[{"type":"llm","key":"a"},{"type":"embedding","key":"e"}]}"#;
    let server = serve(vec![(200, "application/json", body.into())]).await;
    let service = service(ProviderKind::LmStudio, &server.url);

    let models = AiClient::new()
        .list_models(&Connection::new(&service))
        .await
        .unwrap();

    assert_eq!(models.len(), 1);
    assert!(server.requests.lock().unwrap()[0].starts_with("GET /api/v1/models "));
}

#[tokio::test]
async fn tells_a_dead_proxy_from_a_dead_service() {
    // Bind and drop to get a port nothing listens on.
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let dead = format!("http://127.0.0.1:{port}");
    let service = service(ProviderKind::OpenAiCompatible, &dead);
    let client = AiClient::new();
    let request = ChatRequest::user("m", "p");

    let direct = client
        .chat(&Connection::new(&service), &request, |_| {})
        .await;
    assert!(matches!(direct, Err(Error::Unreachable(_))), "{direct:?}");

    for kind in ProxyKind::ALL {
        let proxy = ProxyConfig {
            kind,
            host: "127.0.0.1".into(),
            port,
        };
        let connection = Connection::new(&service).with_proxy(Some(&proxy));
        let proxied = client.chat(&connection, &request, |_| {}).await;
        assert!(
            matches!(proxied, Err(Error::Proxy(_))),
            "{kind:?} {proxied:?}"
        );
    }
}

#[tokio::test]
async fn gives_up_on_a_silent_service() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let holder = tokio::spawn(async move {
        let (_socket, _) = listener.accept().await.unwrap();
        tokio::time::sleep(Duration::from_secs(5)).await;
    });
    let client = AiClient::with_timeouts(Timeouts {
        read: Duration::from_millis(200),
        ..Timeouts::default()
    });
    let service = service(ProviderKind::OpenAiCompatible, &url);

    let (result, _) = ask(&client, &service, ChatRequest::user("m", "p")).await;

    assert_eq!(result, Err(Error::Timeout));
    holder.abort();
}

#[tokio::test]
async fn collects_a_streamed_tool_call() {
    let body = sse(&[
        r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"weather","arguments":"{\"city\":"}}]}}]}"#,
        r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Paris\"}"}}]}}]}"#,
        r#"{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
        "[DONE]",
    ]);
    let server = serve(vec![(200, "text/event-stream", body)]).await;
    let service = service(ProviderKind::OpenAiCompatible, &server.url);
    let request = ChatRequest::user("m", "p").with_tool(Tool::new(
        "weather",
        "Weather of a city",
        serde_json::json!({"type": "object"}),
    ));

    let answer = AiClient::new()
        .complete(&Connection::new(&service), &request, |_| {})
        .await
        .unwrap();

    assert_eq!(answer.text, "");
    assert_eq!(answer.tool_calls[0].name, "weather");
    assert_eq!(answer.tool_calls[0].arguments["city"], "Paris");
}

#[tokio::test]
async fn drops_a_refused_temperature_and_remembers_it() {
    let refusal = r#"{"error":{"message":"`temperature` is deprecated for this model."}}"#;
    let answer = r#"{"content":[{"type":"text","text":"ok"}]}"#;
    let json = "application/json";
    let server = serve(vec![
        (400, json, refusal.into()),
        (200, json, answer.into()),
        (200, json, answer.into()),
    ])
    .await;
    let service = service(ProviderKind::AnthropicCompatible, &server.url);
    let client = AiClient::new();
    let request = ChatRequest::user("m", "p")
        .with_temperature(0.5)
        .with_stream(false);

    for _ in 0..2 {
        let (result, _) = ask(&client, &service, request.clone()).await;
        assert_eq!(result.as_deref(), Ok("ok"));
    }

    let requests = server.requests.lock().unwrap();
    let sent: Vec<bool> = requests
        .iter()
        .map(|request| request.contains("\"temperature\":0.5"))
        .collect();
    assert_eq!(sent, [true, false, false]);
}

#[tokio::test]
async fn a_json_answer_is_unwrapped_or_refused() {
    let reply = |text: &str| serde_json::json!({"choices":[{"message":{"content": text}}]});
    let json = "application/json";
    let server = serve(vec![
        (200, json, reply("```json\n{\"a\": 1}\n```").to_string()),
        (200, json, reply("Sure! {\"a\": 1}").to_string()),
    ])
    .await;
    let service = service(ProviderKind::OpenAiCompatible, &server.url);
    let client = AiClient::new();
    let request = ChatRequest::user("m", "p").with_json().with_stream(false);

    let (fenced, _) = ask(&client, &service, request.clone()).await;
    assert_eq!(fenced.as_deref(), Ok("{\"a\": 1}"));
    let (chatty, _) = ask(&client, &service, request).await;
    assert!(matches!(chatty, Err(Error::NotJson(_))), "{chatty:?}");
}
