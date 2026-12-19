/// Why a request to an AI service failed.
///
/// The variants are what a user can act on; an application turns each into a sentence of
/// its own language. [`Error::code`] gives a stable name for that lookup.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The key is missing, wrong, expired or out of credit.
    #[error("the service rejected the key: {0}")]
    Unauthorized(String),
    /// Refused without the key being looked at, typically a geographic block.
    #[error("the service refused the request without looking at the key: {0}")]
    Blocked(String),
    #[error("the model returned an empty answer")]
    Empty,
    #[error("the model cannot reason as asked: {0}")]
    NoReasoning(String),
    #[error("the model cannot be shown an image: {0}")]
    NoVision(String),
    /// A JSON answer was asked for and this came instead, typically cut off at the output
    /// limit.
    #[error("the model did not answer in JSON: {0}")]
    NotJson(String),
    #[error("the service did not answer in time")]
    Timeout,
    #[error("the proxy could not be reached: {0}")]
    Proxy(String),
    #[error("the service could not be reached: {0}")]
    Unreachable(String),
    /// An `https` address was asked for on Android before [`crate::android`] was set up.
    #[error("secure connections are not set up on this platform yet")]
    NotInitialized,
    /// Anything else, in the service's own words.
    #[error("{0}")]
    Service(String),
}

impl Error {
    pub fn code(&self) -> &'static str {
        match self {
            Error::Unauthorized(_) => "unauthorized",
            Error::Blocked(_) => "blocked",
            Error::Empty => "empty",
            Error::NoReasoning(_) => "noReasoning",
            Error::NoVision(_) => "noVision",
            Error::NotJson(_) => "notJson",
            Error::Timeout => "timeout",
            Error::Proxy(_) => "proxy",
            Error::Unreachable(_) => "unreachable",
            Error::NotInitialized => "notInitialized",
            Error::Service(_) => "service",
        }
    }
}
