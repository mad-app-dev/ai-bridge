//! One client for several AI protocols.
//!
//! A [`ProviderKind`] is an entry of the service list: a brand name, a default address and
//! the [`Protocol`] it speaks. Several providers share one protocol and differ only in the
//! address and a few quirks. A [`Service`] is the user's configuration of one provider, and
//! [`AiClient`] sends requests to it.
//!
//! ```no_run
//! # async fn run() -> Result<(), ai_bridge::Error> {
//! use ai_bridge::{AiClient, ChatRequest, Connection, ProviderKind, Service};
//!
//! let service = Service::new(ProviderKind::LmStudio);
//! let answer = AiClient::new()
//!     .chat(
//!         &Connection::new(&service),
//!         &ChatRequest::user("google/gemma-4-e4b", "Say hello"),
//!         |event| println!("{event:?}"),
//!     )
//!     .await?;
//! # Ok(())
//! # }
//! ```
//!
//! [`AiClient::chat`] returns the text of the answer, [`AiClient::complete`] also the tool
//! calls. A request is cancelled by dropping its future.

#[cfg(target_os = "android")]
pub mod android;
mod chat;
mod client;
mod diagnosis;
mod error;
mod known_models;
mod model;
mod protocol;
mod provider;
mod proxy;
mod reasoning;
mod service;

pub use chat::{
    Answer, ChatRequest, Image, Message, Opaque, Part, ResponseFormat, Role, StreamEvent, Tool,
    ToolCall, ToolChoice, ToolResult,
};
pub use client::{AiClient, Connection, Probe, Timeouts};
pub use error::Error;
pub use model::ModelInfo;
pub use protocol::Protocol;
pub use provider::ProviderKind;
pub use proxy::{ProxyConfig, ProxyKind};
pub use reasoning::ReasoningLevel;
pub use service::{Service, ServiceBook};
