/// The kind of proxy a request travels through.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ProxyKind {
    #[default]
    Socks5,
    Socks4,
    Http,
}

impl ProxyKind {
    pub const ALL: [ProxyKind; 3] = [Self::Socks5, Self::Socks4, Self::Http];

    pub fn id(self) -> &'static str {
        match self {
            Self::Socks5 => "socks5",
            Self::Socks4 => "socks4",
            Self::Http => "http",
        }
    }

    /// Unknown names fall back to SOCKS5.
    pub fn by_id(id: &str) -> Self {
        Self::ALL
            .into_iter()
            .find(|kind| kind.id().eq_ignore_ascii_case(id))
            .unwrap_or_default()
    }

    pub fn default_port(self) -> u16 {
        match self {
            Self::Socks5 | Self::Socks4 => 1080,
            Self::Http => 8080,
        }
    }

    /// The SOCKS schemes resolve host names on the proxy's side: a service that is blocked
    /// here is often one whose name does not resolve usefully here either.
    fn scheme(self) -> &'static str {
        match self {
            Self::Socks5 => "socks5h",
            Self::Socks4 => "socks4a",
            Self::Http => "http",
        }
    }
}

/// Where the proxy is. Whether to use it is a per-service choice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProxyConfig {
    pub kind: ProxyKind,
    pub host: String,
    pub port: u16,
}

impl ProxyConfig {
    pub fn url(&self) -> String {
        let host = self.host.trim();
        // A bare IPv6 address needs brackets to be told apart from the port.
        if host.contains(':') && !host.starts_with('[') {
            format!("{}://[{}]:{}", self.kind.scheme(), host, self.port)
        } else {
            format!("{}://{}:{}", self.kind.scheme(), host, self.port)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spells_each_kind_as_a_url() {
        let at = |kind| ProxyConfig {
            kind,
            host: " proxy.example ".into(),
            port: 1080,
        };
        assert_eq!(at(ProxyKind::Socks5).url(), "socks5h://proxy.example:1080");
        assert_eq!(at(ProxyKind::Socks4).url(), "socks4a://proxy.example:1080");
        assert_eq!(at(ProxyKind::Http).url(), "http://proxy.example:1080");
    }

    #[test]
    fn brackets_an_ipv6_host() {
        let proxy = ProxyConfig {
            kind: ProxyKind::Http,
            host: "::1".into(),
            port: 8080,
        };
        assert_eq!(proxy.url(), "http://[::1]:8080");
    }

    #[test]
    fn reads_names_and_falls_back_to_socks5() {
        assert_eq!(ProxyKind::by_id("HTTP"), ProxyKind::Http);
        assert_eq!(ProxyKind::by_id("socks4"), ProxyKind::Socks4);
        assert_eq!(ProxyKind::by_id("nonsense"), ProxyKind::Socks5);
    }
}
