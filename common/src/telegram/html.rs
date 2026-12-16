//! HTML formatting helpers for Telegram `parse_mode=HTML` messages.
//!
//! Every dynamic value must pass through these helpers before it is placed
//! into a message, so market questions or trader names containing `<`, `>`,
//! `&` cannot break the markup.

/// Escape the three characters Telegram's HTML parser treats as markup.
/// `&` must be replaced first so the entities added for `<` and `>` survive.
pub fn escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Bold text; the content is escaped.
pub fn b(s: &str) -> String {
    format!("<b>{}</b>", escape(s))
}

/// Italic text; the content is escaped.
pub fn i(s: &str) -> String {
    format!("<i>{}</i>", escape(s))
}

/// Monospace inline code; the content is escaped.
pub fn code(s: &str) -> String {
    format!("<code>{}</code>", escape(s))
}

/// Hyperlink. The text is escaped, and the URL is escaped for use inside a
/// double-quoted `href` attribute.
pub fn link(text: &str, url: &str) -> String {
    let url = escape(url).replace('"', "&quot;");
    format!("<a href=\"{url}\">{}</a>", escape(text))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escape_replaces_html_special_chars() {
        assert_eq!(escape("a<b>&c"), "a&lt;b&gt;&amp;c");
    }

    #[test]
    fn escape_leaves_markdown_chars_untouched() {
        assert_eq!(escape("_*[`"), "_*[`");
    }

    #[test]
    fn b_wraps_and_escapes() {
        assert_eq!(b("x<y"), "<b>x&lt;y</b>");
    }

    #[test]
    fn i_wraps_and_escapes() {
        assert_eq!(i("a&b"), "<i>a&amp;b</i>");
    }

    #[test]
    fn code_wraps_without_escaping_unicode() {
        assert_eq!(code("€1.00"), "<code>€1.00</code>");
    }

    #[test]
    fn link_escapes_text_and_url_quotes() {
        assert_eq!(
            link("Q&A", "https://p.com/a?b=1&c=\"2\""),
            "<a href=\"https://p.com/a?b=1&amp;c=&quot;2&quot;\">Q&amp;A</a>"
        );
    }
}
