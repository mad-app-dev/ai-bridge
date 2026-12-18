//! Reading what a service meant by a failure. The status code narrows the question; only
//! the body answers it, since services spend one status on several different refusals.

use serde_json::Value;

use crate::Error;

const REPORT_LIMIT: usize = 200;

/// Turns an HTTP status of 400 and above into the error it stands for.
pub(crate) fn from_status(status: u16, body: &str) -> Error {
    match status {
        403 if !refuses_the_key(body) => Error::Blocked(shorten(body)),
        401 | 403 => Error::Unauthorized(format!("HTTP {status} {}", shorten(body))),
        // The order matters: one request can carry a picture, reasoning and a key, and the
        // first two are about something the request asked for.
        400 if refuses_images(body) => Error::NoVision(shorten(body)),
        400 if refuses_reasoning(body) => Error::NoReasoning(shorten(body)),
        400 if denies_the_key(body) => Error::Unauthorized(shorten(body)),
        _ => Error::Service(
            error_message(body).unwrap_or_else(|| format!("HTTP {status} {}", shorten(body))),
        ),
    }
}

/// Whether the body complains about the reasoning switch. Every wording has to name the
/// feature: services reuse one error code for different unsupported features.
pub(crate) fn refuses_reasoning(body: &str) -> bool {
    let lower = body.to_lowercase();
    let names_feature = ["reasoning", "thinking", "effort"]
        .iter()
        .any(|name| lower.contains(name));
    names_feature
        && [
            "unsupported_model_feature",
            "does not support",
            "unsupported",
            "unrecognized",
            "not supported",
            "unknown parameter",
            "invalid value",
            "invalid_value",
            "invalid_parameter",
            "supported values",
            "allowed values",
            "must be one of",
            "must be set",
            "input should be",
            "does not match",
            "cannot be",
            "extra inputs are not permitted",
        ]
        .iter()
        .any(|complaint| lower.contains(complaint))
}

pub(crate) fn refuses_images(body: &str) -> bool {
    let lower = body.to_lowercase();
    (lower.contains("vision") || lower.contains("image"))
        && [
            "unsupported_model_feature",
            "does not support",
            "unsupported",
            "unrecognized",
            "not supported",
            "only supported",
            "invalid content type",
            "cannot process",
        ]
        .iter()
        .any(|complaint| lower.contains(complaint))
}

/// For a 403: does the body talk about the key at all?
pub(crate) fn refuses_the_key(body: &str) -> bool {
    let lower = body.to_lowercase();
    [
        "key",
        "token",
        "auth",
        "credential",
        "permission",
        "quota",
        "billing",
    ]
    .iter()
    .any(|word| lower.contains(word))
}

/// For a 400, which answers every malformed request: the body has to name an API key.
pub(crate) fn denies_the_key(body: &str) -> bool {
    let lower = body.to_lowercase();
    ["api key", "api_key", "apikey", "credential"]
        .iter()
        .any(|name| lower.contains(name))
        && [
            "valid",
            "missing",
            "expired",
            "unauthorized",
            "required",
            "denied",
            "provide",
        ]
        .iter()
        .any(|word| lower.contains(word))
}

/// The sentence the service put into an error body, in any of the shapes in use.
pub(crate) fn error_message(body: &str) -> Option<String> {
    let root: Value = serde_json::from_str(body).ok()?;
    message_of(&root)
}

pub(crate) fn message_of(root: &Value) -> Option<String> {
    let root = root.as_object()?;
    // `"error": null` accompanies successful answers on some gateways.
    if let Some(error) = root.get("error").filter(|error| !error.is_null()) {
        if error.is_object() {
            let text = ["message", "detail", "description"]
                .iter()
                .find_map(|field| text_of(error.get(*field)));
            return Some(text.unwrap_or_else(|| shorten(&error.to_string())));
        }
        return Some(text_of(Some(error)).unwrap_or_else(|| shorten(&error.to_string())));
    }
    if let Some(detail) = text_of(root.get("detail")) {
        return Some(detail);
    }
    if let Some(entries) = root.get("detail").and_then(Value::as_array) {
        let first = entries.first().and_then(|entry| text_of(entry.get("msg")));
        return Some(first.unwrap_or_else(|| shorten(&Value::from(entries.clone()).to_string())));
    }
    // Beside `choices` a top level `message` would be part of the answer.
    if !root.contains_key("choices") && !root.contains_key("content") {
        return text_of(root.get("message"));
    }
    None
}

fn text_of(value: Option<&Value>) -> Option<String> {
    let text = value?.as_str()?.trim();
    (!text.is_empty()).then(|| shorten(text))
}

/// One line of at most a couple of hundred characters.
pub(crate) fn shorten(text: &str) -> String {
    let single = text.split_whitespace().collect::<Vec<_>>().join(" ");
    match single.char_indices().nth(REPORT_LIMIT) {
        Some((end, _)) => format!("{}...", &single[..end]),
        None => single,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognises_the_refusal_to_reason_in_every_wording() {
        for body in [
            r#"{"error":{"message":"Model 'gpt-oss:20b' does not support reasoning.","code":"unsupported_model_feature"}}"#,
            r#"{"error":{"message":"Unrecognized request argument supplied: reasoning_effort"}}"#,
            r#"{"error":{"message":"Unsupported parameter: 'reasoning_effort' is not supported with this model."}}"#,
            r#"{"error":{"message":"Invalid value: 'none'. Supported values are: 'minimal', 'low'.","param":"reasoning_effort"}}"#,
            r#"{"error":{"message":"`reasoning_effort` must be one of `low`, `medium`, or `high`"}}"#,
            r#"{"error":{"message":"'reasoning_effort' : value is not one of the allowed values ['none','default']"}}"#,
            r#"{"error":{"message":"Unrecognized request argument supplied: thinking"}}"#,
            r#"{"error":{"message":"This model does not support thinking mode."}}"#,
            r#"{"error":{"message":"parameter.enable_thinking must be set to false for non-streaming calls"}}"#,
            r#"{"type":"error","error":{"type":"invalid_request_error","message":"thinking.type: Input should be 'adaptive'"}}"#,
            r#"{"error":{"message":"Thinking cannot be disabled for this model."}}"#,
            r#"{"type":"error","error":{"message":"This model does not support the effort parameter."}}"#,
        ] {
            assert!(refuses_reasoning(body), "{body}");
        }
    }

    #[test]
    fn leaves_other_failures_alone() {
        for body in [
            r#"{"error":{"message":"Rate limit exceeded."}}"#,
            r#"{"error":{"message":"Unsupported parameter: 'seed'"}}"#,
            r#"{"error":{"message":"Invalid value: 'gpt-9'.","param":"model"}}"#,
            "",
        ] {
            assert!(!refuses_reasoning(body), "{body}");
        }
    }

    #[test]
    fn a_refused_picture_and_a_refused_reasoning_are_told_apart() {
        let picture = r#"{"error":{"message":"Model 'gpt-oss:20b' does not support vision input.","code":"unsupported_model_feature"}}"#;
        assert!(refuses_images(picture));
        assert!(!refuses_reasoning(picture));
        let reasoning = r#"{"error":{"message":"Model 'gpt-oss:20b' does not support reasoning.","code":"unsupported_model_feature"}}"#;
        assert!(!refuses_images(reasoning));
        assert!(refuses_images(
            r#"{"error":{"message":"Invalid content type. image_url is only supported by certain models."}}"#
        ));
        assert!(!refuses_images(
            r#"{"error":{"message":"Rate limit exceeded."}}"#
        ));
    }

    #[test]
    fn a_403_that_says_nothing_about_the_key_is_a_block() {
        let block = r#"{"error":{"type":"forbidden","message":"Request not allowed"}}"#;
        assert!(matches!(from_status(403, block), Error::Blocked(_)));
        assert!(matches!(
            from_status(403, r#"{"error":{"message":"Forbidden"}}"#),
            Error::Blocked(_)
        ));
        for body in [
            r#"{"error":{"message":"Invalid API Key","code":"invalid_api_key"}}"#,
            r#"{"error":{"message":"You exceeded your current quota."}}"#,
            r#"{"error":{"message":"Your account is not authorized to use this model."}}"#,
        ] {
            assert!(
                matches!(from_status(403, body), Error::Unauthorized(_)),
                "{body}"
            );
        }
        assert!(matches!(from_status(401, ""), Error::Unauthorized(_)));
    }

    #[test]
    fn a_400_is_about_the_key_only_when_it_names_one() {
        for body in [
            r#"{"error":{"code":400,"message":"Please pass a valid API key","status":"INVALID_ARGUMENT"}}"#,
            r#"{"error":{"message":"Missing credentials for this request."}}"#,
        ] {
            assert!(
                matches!(from_status(400, body), Error::Unauthorized(_)),
                "{body}"
            );
        }
        let length =
            r#"{"error":{"message":"This model's maximum context length is 8192 tokens."}}"#;
        assert_eq!(
            from_status(400, length),
            Error::Service("This model's maximum context length is 8192 tokens.".into())
        );
    }

    #[test]
    fn shows_what_the_service_said() {
        for (body, message) in [
            (
                r#"{"error":{"message":"Rate limit exceeded.","code":"429"}}"#,
                "Rate limit exceeded.",
            ),
            (r#"{"detail":"Not authenticated"}"#, "Not authenticated"),
            (
                r#"{"detail":[{"loc":["body"],"msg":"field required"}]}"#,
                "field required",
            ),
            (r#"{"error":"something broke"}"#, "something broke"),
            (r#"{"message":"something broke"}"#, "something broke"),
        ] {
            assert_eq!(error_message(body).as_deref(), Some(message), "{body}");
        }
        assert_eq!(
            error_message(r#"{"choices":[{"message":{"content":"Hello"}}],"message":"x"}"#),
            None
        );
        assert_eq!(error_message(r#"{"error":null,"choices":[]}"#), None);
        assert_eq!(error_message("not json"), None);
    }

    #[test]
    fn a_body_without_a_message_is_quoted_with_the_status() {
        assert_eq!(
            from_status(429, "slow\n  down"),
            Error::Service("HTTP 429 slow down".into())
        );
    }

    #[test]
    fn long_text_is_cut_on_a_character_boundary() {
        let cut = shorten(&"ё".repeat(300));
        assert_eq!(cut.chars().count(), REPORT_LIMIT + 3);
    }
}
