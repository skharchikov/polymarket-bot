use serde_json::{Value, json};

/// Button colour; unstyled buttons use the app's default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Style {
    /// Green.
    Success,
    /// Red.
    Danger,
}

/// One inline-keyboard button.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Button {
    Callback {
        text: String,
        data: String,
        style: Option<Style>,
    },
    Url {
        text: String,
        url: String,
    },
}

impl Button {
    pub fn cb(text: impl Into<String>, data: impl Into<String>) -> Self {
        Button::Callback {
            text: text.into(),
            data: data.into(),
            style: None,
        }
    }

    /// A green callback button.
    pub fn success(text: impl Into<String>, data: impl Into<String>) -> Self {
        Button::Callback {
            text: text.into(),
            data: data.into(),
            style: Some(Style::Success),
        }
    }

    /// A red callback button.
    pub fn danger(text: impl Into<String>, data: impl Into<String>) -> Self {
        Button::Callback {
            text: text.into(),
            data: data.into(),
            style: Some(Style::Danger),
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
            Button::Callback { text, data, style } => {
                let mut v = json!({"text": text, "callback_data": data});
                if let Some(style) = style {
                    v["style"] = json!(match style {
                        Style::Success => "success",
                        Style::Danger => "danger",
                    });
                }
                v
            }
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
    fn coloured_buttons_carry_a_style() {
        let kb = Keyboard::new().row(vec![Button::success("F", "a"), Button::danger("U", "b")]);
        assert_eq!(
            kb.to_reply_markup(),
            serde_json::json!({"inline_keyboard":[[
                {"text":"F","callback_data":"a","style":"success"},
                {"text":"U","callback_data":"b","style":"danger"}
            ]]})
        );
    }

    #[test]
    fn empty_keyboard_is_empty() {
        assert!(Keyboard::new().is_empty());
    }
}
