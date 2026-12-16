use serde_json::{Value, json};

/// One inline-keyboard button.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Button {
    Callback { text: String, data: String },
    Url { text: String, url: String },
}

impl Button {
    pub fn cb(text: impl Into<String>, data: impl Into<String>) -> Self {
        Button::Callback {
            text: text.into(),
            data: data.into(),
        }
    }

    pub fn url(text: impl Into<String>, url: impl Into<String>) -> Self {
        Button::Url {
            text: text.into(),
            url: url.into(),
        }
    }

    fn to_json(&self) -> Value {
        match self {
            Button::Callback { text, data } => json!({"text": text, "callback_data": data}),
            Button::Url { text, url } => json!({"text": text, "url": url}),
        }
    }
}

/// Inline keyboard: rows of buttons.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Keyboard {
    pub rows: Vec<Vec<Button>>,
}

impl Keyboard {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn row(mut self, buttons: Vec<Button>) -> Self {
        self.rows.push(buttons);
        self
    }

    pub fn is_empty(&self) -> bool {
        self.rows.iter().all(|r| r.is_empty())
    }

    pub fn to_reply_markup(&self) -> Value {
        let rows: Vec<Vec<Value>> = self
            .rows
            .iter()
            .map(|r| r.iter().map(Button::to_json).collect())
            .collect();
        json!({ "inline_keyboard": rows })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keyboard_serialises_to_inline_keyboard() {
        let kb = Keyboard::new().row(vec![
            Button::cb("A", "v1:home"),
            Button::url("P", "https://x"),
        ]);
        assert!(!kb.is_empty());
        assert_eq!(
            kb.to_reply_markup(),
            serde_json::json!({"inline_keyboard":[[
                {"text":"A","callback_data":"v1:home"},
                {"text":"P","url":"https://x"}
            ]]})
        );
    }

    #[test]
    fn empty_keyboard_is_empty() {
        assert!(Keyboard::new().is_empty());
    }
}
