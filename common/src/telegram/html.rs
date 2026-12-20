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

/// Split off the first unit of HTML text: a whole tag, a whole entity or one
/// character. Returns its byte length and its visible width (UTF-16 units).
fn next_unit(s: &str) -> Option<(usize, usize)> {
    let c = s.chars().next()?;
    let closer = match c {
        '<' => s.find('>').map(|i| (i + 1, 0)),
        '&' => s.find(';').filter(|i| *i <= 8).map(|i| (i + 1, 1)),
        _ => None,
    };
    Some(closer.unwrap_or((c.len_utf8(), c.len_utf16())))
}

/// Length as Telegram counts it: without tags, an entity as one character.
pub fn visible_len(s: &str) -> usize {
    let (mut at, mut len) = (0, 0);
    while let Some((bytes, width)) = next_unit(&s[at..]) {
        at += bytes;
        len += width;
    }
    len
}

/// The longest prefix of at most `max` visible characters that leaves no tag
/// open, ending at a line break when there is one.
pub fn truncate_visible(s: &str, max: usize) -> &str {
    let (mut at, mut len, mut depth) = (0, 0, 0_i32);
    let (mut balanced, mut line) = (0, None);
    while let Some((bytes, width)) = next_unit(&s[at..]) {
        if len + width > max {
            return &s[..line.unwrap_or(balanced)];
        }
        let unit = &s[at..at + bytes];
        if depth == 0 && unit == "\n" {
            line = Some(at);
        }
        if width == 0 {
            depth += if unit.starts_with("</") { -1 } else { 1 };
        }
        at += bytes;
        len += width;
        if depth == 0 {
            balanced = at;
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visible_len_skips_tags_and_counts_entities_once() {
        assert_eq!(visible_len(&link("Q&A", "https://p.com/long")), 3);
        assert_eq!(visible_len("a & b"), 5);
        assert_eq!(visible_len("🟢"), 2);
    }

    #[test]
    fn truncate_visible_never_splits_markup() {
        assert_eq!(truncate_visible("<b>ab</b>", 2), "<b>ab</b>");
        assert_eq!(truncate_visible("x<b>ab</b>", 2), "x");
        assert_eq!(truncate_visible("a&amp;b", 2), "a&amp;");
        assert_eq!(truncate_visible("one\n<b>two</b>", 5), "one");
    }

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
