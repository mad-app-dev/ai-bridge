//! The user's configuration of the service list.

use serde::{Deserialize, Serialize};

use crate::model::sort_models;
use crate::{ModelInfo, ProviderKind};

/// The configuration of one provider. The field names are the stored JSON format.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Service {
    #[serde(rename = "type")]
    pub kind_id: String,
    pub url: String,
    /// The key as the application stores it, typically encrypted. The client never reads
    /// it: the plain key is passed with [`crate::Connection`].
    pub api_key: String,
    pub proxy_enabled: bool,
    /// The model chosen for text requests.
    pub model: String,
    /// The model chosen for requests with a picture.
    pub image_model: String,
    pub models: Vec<ModelInfo>,
}

impl Service {
    pub fn new(kind: ProviderKind) -> Self {
        Self {
            kind_id: kind.id().into(),
            url: kind.base_url().into(),
            proxy_enabled: kind.proxy_by_default(),
            ..Self::default()
        }
    }

    pub fn kind(&self) -> ProviderKind {
        ProviderKind::by_id(&self.kind_id)
    }

    /// Repairs what a hand edited or truncated file may hold.
    pub fn normalize(&mut self) {
        let kind = self.kind();
        self.kind_id = kind.id().into();
        if self.url.trim().is_empty() {
            self.url = kind.base_url().into();
        }
    }

    pub fn find_model(&self, id: &str) -> Option<&ModelInfo> {
        self.models.iter().find(|model| model.id == id)
    }

    /// Known to reason.
    pub fn can_model_reason(&self, id: &str) -> bool {
        self.find_model(id).is_some_and(|model| model.reasoning)
    }

    /// Not known to refuse reasoning. The stored list may only veto the switch: a model it
    /// does not mention is still asked.
    pub fn may_model_reason(&self, id: &str) -> bool {
        !self.kind().describes_models() || self.find_model(id).is_none_or(|model| model.reasoning)
    }

    /// Not known to refuse streaming. Streaming is part of the protocols themselves, so a
    /// list that says nothing about models, or a model the stored list does not mention
    /// (no list was fetched yet), is assumed to stream.
    pub fn can_model_stream(&self, id: &str) -> bool {
        !self.kind().describes_models() || self.find_model(id).is_none_or(|model| model.streaming)
    }

    pub fn offers_model_for_text(&self, model: &ModelInfo) -> bool {
        !self.kind().describes_models() || model.text
    }

    pub fn offers_model_for_images(&self, model: &ModelInfo) -> bool {
        !self.kind().describes_models() || model.vision
    }

    /// Whether the stored list is worth showing without asking the service again.
    pub fn has_usable_model_list(&self) -> bool {
        self.models.iter().any(|model| model.text || model.vision)
    }

    /// Writes what a test request proved, adding a model the list never named.
    pub fn record_test(&mut self, id: &str, reasoning: bool, streaming: bool, vision: bool) {
        match self.models.iter_mut().find(|model| model.id == id) {
            Some(model) => *model = model.clone().tested(reasoning, streaming, vision),
            None => self
                .models
                .push(ModelInfo::plain(id).tested(reasoning, streaming, vision)),
        }
        sort_models(&mut self.models);
    }
}

/// Exactly one [`Service`] per provider, in the order of [`ProviderKind::ALL`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServiceBook {
    services: Vec<Service>,
}

impl Default for ServiceBook {
    fn default() -> Self {
        Self::reconcile(Vec::new())
    }
}

impl ServiceBook {
    /// Whatever was loaded, the result has every provider once: missing ones are created,
    /// unknown ones dropped and a duplicate loses to the first of its kind.
    pub fn reconcile(mut loaded: Vec<Service>) -> Self {
        let services = ProviderKind::ALL
            .into_iter()
            .map(|kind| {
                // An unknown id must not pass for the fallback.
                let found = loaded
                    .iter()
                    .position(|s| ProviderKind::find(&s.kind_id) == Some(kind));
                let mut service = match found {
                    Some(index) => loaded.swap_remove_first(index),
                    None => Service::new(kind),
                };
                service.normalize();
                service
            })
            .collect();
        Self { services }
    }

    /// Reads a stored JSON array; anything unreadable yields the defaults.
    pub fn from_json(json: &str) -> Self {
        let entries: Vec<serde_json::Value> = serde_json::from_str(json).unwrap_or_default();
        Self::reconcile(
            entries
                .into_iter()
                .filter_map(|entry| serde_json::from_value(entry).ok())
                .collect(),
        )
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(&self.services).unwrap_or_else(|_| "[]".into())
    }

    pub fn all(&self) -> &[Service] {
        &self.services
    }

    pub fn get(&self, kind: ProviderKind) -> &Service {
        // `reconcile` guarantees one entry per provider.
        self.services
            .iter()
            .find(|service| service.kind() == kind)
            .unwrap_or(&self.services[0])
    }

    pub fn get_mut(&mut self, kind: ProviderKind) -> &mut Service {
        let index = self
            .services
            .iter()
            .position(|service| service.kind() == kind)
            .unwrap_or(0);
        &mut self.services[index]
    }
}

trait RemoveFirst<T> {
    /// Removes by index keeping the order, so that the first duplicate stays first.
    fn swap_remove_first(&mut self, index: usize) -> T;
}

impl<T> RemoveFirst<T> for Vec<T> {
    fn swap_remove_first(&mut self, index: usize) -> T {
        self.remove(index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn book_order(book: &ServiceBook) -> Vec<ProviderKind> {
        book.all().iter().map(Service::kind).collect()
    }

    #[test]
    fn an_empty_or_broken_file_yields_every_provider_in_order() {
        for json in ["", "[]", "null", "{}", "nonsense"] {
            assert_eq!(
                book_order(&ServiceBook::from_json(json)),
                ProviderKind::ALL,
                "{json}"
            );
        }
    }

    #[test]
    fn keeps_what_was_stored_and_drops_the_unknown() {
        let book = ServiceBook::from_json(
            r#"[{"type":"gone","apiKey":"no"},
                {"type":"groq","apiKey":"first","proxyEnabled":false,"model":"m"},
                {"type":"groq","apiKey":"second"}, null, 5]"#,
        );
        assert_eq!(book_order(&book), ProviderKind::ALL);
        let groq = book.get(ProviderKind::Groq);
        assert_eq!(groq.api_key, "first");
        assert_eq!(groq.model, "m");
        // Turned off by the user, so the default does not come back.
        assert!(!groq.proxy_enabled);
        assert_eq!(book.get(ProviderKind::Llm7).api_key, "");
    }

    #[test]
    fn any_address_is_kept_and_a_missing_one_is_restored() {
        let book = ServiceBook::from_json(
            r#"[{"type":"deepseek","url":"http://elsewhere"},
                {"type":"claude","url":"http://gateway","apiKey":"k"},
                {"type":"lmstudio","url":"  "}]"#,
        );
        assert_eq!(book.get(ProviderKind::DeepSeek).url, "http://elsewhere");
        let anthropic = book.get(ProviderKind::Anthropic);
        assert_eq!(anthropic.kind_id, "anthropic");
        assert_eq!(anthropic.url, "http://gateway");
        assert_eq!(anthropic.api_key, "k");
        assert_eq!(
            book.get(ProviderKind::LmStudio).url,
            "http://localhost:1234"
        );
    }

    #[test]
    fn survives_a_round_trip_under_the_stored_names() {
        let mut book = ServiceBook::default();
        book.get_mut(ProviderKind::Qwen).image_model = "qwen-vl".into();
        let json = book.to_json();
        assert!(json.contains("\"imageModel\": \"qwen-vl\""));
        assert!(json.contains("\"proxyEnabled\""));
        assert_eq!(ServiceBook::from_json(&json), book);
    }

    fn with_model(kind: ProviderKind, model: ModelInfo) -> Service {
        Service {
            models: vec![model],
            ..Service::new(kind)
        }
    }

    #[test]
    fn a_described_list_is_believed_and_a_silent_one_has_no_say() {
        let silent = ModelInfo {
            id: "m".into(),
            ..ModelInfo::default()
        };
        let described = with_model(ProviderKind::Groq, silent.clone());
        assert!(!described.may_model_reason("m"));
        assert!(described.may_model_reason("unlisted"));
        assert!(!described.can_model_stream("m"));
        assert!(described.can_model_stream("unlisted"));
        assert!(Service::new(ProviderKind::LmStudio).can_model_stream("any"));
        assert!(!described.offers_model_for_images(&silent));
        assert!(!described.has_usable_model_list());

        let gateway = with_model(ProviderKind::OpenAi, silent.clone());
        assert!(gateway.may_model_reason("m"));
        assert!(!gateway.can_model_reason("m"));
        assert!(gateway.can_model_stream("m"));
        assert!(gateway.offers_model_for_text(&silent));
    }

    #[test]
    fn a_test_result_is_written_back() {
        let mut service = with_model(ProviderKind::Llm7, ModelInfo::plain("m"));
        service.models[0].vision = false;
        service.record_test("m", true, true, true);
        assert!(service.can_model_reason("m") && service.find_model("m").unwrap().vision);
        // A test without a picture cannot take the flag away.
        service.record_test("m", false, true, false);
        assert!(service.find_model("m").unwrap().vision);
        service.record_test("new", true, false, false);
        assert!(service.can_model_reason("new"));
        assert_eq!(service.models.len(), 2);
    }
}
