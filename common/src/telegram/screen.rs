use super::keyboard::Keyboard;

/// A renderable message: HTML text plus its inline keyboard.
#[derive(Debug, Clone)]
pub struct Screen {
    pub text: String,
    pub keyboard: Keyboard,
}

/// Who a screen is rendered for.
#[derive(Debug, Clone)]
pub struct Viewer {
    pub chat_id: String,
    pub is_owner: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn viewer_and_screen_construct() {
        let s = Screen {
            text: "t".into(),
            keyboard: Keyboard::new(),
        };
        let v = Viewer {
            chat_id: "1".into(),
            is_owner: true,
        };
        assert!(s.keyboard.is_empty() && v.is_owner);
    }
}
