# CLAUDE.md

Guidance for working on this crate. Reply to the user in Russian; everything written into
the repository (code, comments, commit messages, documentation) is in English.

The repository is public: never commit keys, local addresses, paths or anything else about
the machine or person working on it.

## Purpose

The AI part of several applications: it grows independently of any of them, so its public
API stays free of application concerns (no UI texts, no settings files, no key storage).

## Layout

- `provider.rs` - the service list. A new service is a `ProviderKind` entry **appended** to
  the enum and to `ALL`: stored configurations keep that order.
- `protocol/` - one module per wire protocol implementing `Wire`. A new protocol is a new
  module plus a `Protocol` variant.
- `protocol/mod.rs` - also `Tuning`: what is given up when a service refuses a setting.
- `chat.rs` - the request, the answer and their parts.
- `client.rs` - sending, streaming, probing, the reasoning fallback chain.
- `diagnosis.rs` - what a refusal means. Status codes are not enough: services spend 400,
  403 and one error code on different refusals, so the body decides.
- `known_models.rs` - rules for services whose model lists carry names only.
- `service.rs` - the stored configuration; its JSON field names are a format.

## Things to keep

- A wording added to `refuses_reasoning` or `refuses_images` must also name the feature.
- Every step of `Tuning::adjust` is taken at most once, so a refused request cannot loop.
- A part a service wants back unchanged travels as `Opaque`, tagged with its protocol.
- The stored model list may only veto the reasoning switch, never be required for it.
- A connection without a proxy ignores the system proxy settings.
- On Android an `https` request before `android::init_*` is `Error::NotInitialized`, never
  the panic of `rustls-platform-verifier`; check with `cargo clippy --target
  aarch64-linux-android` (the C compiler of the NDK in `CC_aarch64_linux_android`).
- Reasoning models stream their thinking apart from the answer; it is never part of it.
- Tests use the loopback interface only. Public types are `#[non_exhaustive]` where they
  are expected to grow.
