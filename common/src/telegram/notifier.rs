use super::screen::{Screen, Viewer};
use super::update::{Update, orphan_callback_ids, parse_updates};
use anyhow::{Context, Result};
use reqwest::Client;
use std::sync::atomic::{AtomicI64, Ordering};

/// Outcome of a failed Telegram send, used to decide whether to prune a subscriber.
#[derive(Debug)]
pub enum SendError {
    /// The chat is gone for this bot (blocked / not found / deactivated) — prune it.
    Permanent(String),
    /// Temporary failure (rate limit, server error, network) — keep the subscriber.
    Transient(String),
}

impl std::fmt::Display for SendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SendError::Permanent(m) => write!(f, "permanent: {m}"),
            SendError::Transient(m) => write!(f, "transient: {m}"),
        }
    }
}

impl std::error::Error for SendError {}

/// Classify a Telegram sendMessage failure. `error_code` is Telegram's numeric
/// code (None for a transport/network error). Permanent (chat unreachable,
/// prune it) is any 403, or a 400 whose description says the chat/user is
/// gone. Every other 400 (bad markup, invalid button data, ...) is our own
/// bug and must never prune subscribers.
pub fn classify_telegram_error(error_code: Option<i64>, body: &str) -> SendError {
    const GONE: [&str; 5] = [
        "chat not found",
        "user is deactivated",
        "bot was blocked",
        "chat_id is empty",
        "peer_id_invalid",
    ];
    let lower = body.to_lowercase();
    match error_code {
        Some(403) => SendError::Permanent(body.to_string()),
        Some(400) if GONE.iter().any(|g| lower.contains(g)) => {
            SendError::Permanent(body.to_string())
        }
        _ => SendError::Transient(body.to_string()),
    }
}

/// Which bot a notifier belongs to — used to scope subscribers per bot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BotKind {
    Trading,
    Copy,
}

impl BotKind {
    /// Storage/DB key form.
    pub fn as_str(&self) -> &'static str {
        match self {
            BotKind::Trading => "trading",
            BotKind::Copy => "copy",
        }
    }
}

/// Result of a broadcast: chats we reached, and chats that permanently failed
/// (to be deactivated by the prune worker). Transient failures are omitted.
#[derive(Debug, Default)]
pub struct BroadcastResponse {
    pub sent: Vec<String>,
    pub failed: Vec<String>,
}

/// Disclaimer appended to the last chunk of every message (HTML).
const FOOTER: &str = "\n\n<i>This is not financial advice. Do your own research.</i>";

/// Result of a card broadcast: `(chat_id, message_id)` delivered, and chats
/// that permanently failed (to be pruned). Transient failures are omitted.
#[derive(Debug, Default)]
pub struct CardBroadcast {
    pub delivered: Vec<(String, i64)>,
    pub failed: Vec<String>,
}

const TELEGRAM_MAX_CHARS: usize = 4096;

/// True when a Telegram error body says the edit changed nothing.
pub(crate) fn is_not_modified(body: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(body)
        .ok()
        .and_then(|v| {
            v["description"]
                .as_str()
                .map(|d| d.contains("message is not modified"))
        })
        .unwrap_or_else(|| body.contains("message is not modified"))
}

/// Card text + footer, truncated (with a trailing `…`) to fit in 4096 chars.
pub(crate) fn card_text(text: &str) -> String {
    let budget = TELEGRAM_MAX_CHARS - FOOTER.chars().count();
    if text.chars().count() <= budget {
        return format!("{text}{FOOTER}");
    }
    let mut t: String = text.chars().take(budget - 1).collect();
    // Lines are tag-balanced, so cutting at a newline never leaves an open pair.
    if let Some(i) = t.rfind('\n') {
        t.truncate(i);
    }
    // Don't leave a dangling tag or entity at the cut.
    let mut cut = t.len();
    if let Some(i) = t.rfind('<')
        && !t[i..].contains('>')
    {
        cut = cut.min(i);
    }
    if let Some(i) = t.rfind('&')
        && !t[i..].contains(';')
    {
        cut = cut.min(i);
    }
    t.truncate(cut);
    t.push('…');
    format!("{t}{FOOTER}")
}

fn card_body(chat_id: &str, screen: &Screen) -> serde_json::Value {
    let mut body = serde_json::json!({
        "chat_id": chat_id,
        "text": card_text(&screen.text),
        "parse_mode": "HTML",
        "link_preview_options": {"is_disabled": true},
    });
    if !screen.keyboard.is_empty() {
        body["reply_markup"] = screen.keyboard.to_reply_markup();
    }
    body
}

/// Telegram sendMessage request body.
#[derive(serde::Serialize)]
struct SendMessagePayload<'a> {
    chat_id: &'a str,
    text: &'a str,
    parse_mode: &'a str,
    disable_web_page_preview: bool,
}

pub struct TelegramNotifier {
    client: Client,
    bot_token: String,
    chat_id: String,
    bot_kind: BotKind,
    /// Last processed update_id for polling
    last_update_id: AtomicI64,
}

impl TelegramNotifier {
    pub fn new(bot_token: &str, chat_id: &str, bot_kind: BotKind) -> Self {
        Self {
            client: Client::new(),
            bot_token: bot_token.to_string(),
            chat_id: chat_id.to_string(),
            bot_kind,
            last_update_id: AtomicI64::new(0),
        }
    }

    /// The bot identity ("trading"/"copy") used to scope subscribers.
    pub fn bot_kind(&self) -> &str {
        self.bot_kind.as_str()
    }

    /// The owner's chat id.
    pub fn owner_chat_id(&self) -> &str {
        &self.chat_id
    }

    /// Check if a chat_id belongs to the bot owner.
    pub fn is_owner(&self, chat_id: &str) -> bool {
        chat_id == self.chat_id
    }

    pub async fn send(&self, message: &str) -> Result<()> {
        self.send_to(&self.chat_id, message).await
    }

    /// Send to owner + all subscribers. Pure send: reports which chats succeeded
    /// and which PERMANENTLY failed (blocked / chat not found). It does NOT touch
    /// the DB — the caller routes `failed` to the prune worker. Transient failures
    /// (rate-limit / server error) are kept (not reported as failed) and retried
    /// on the next broadcast.
    pub async fn broadcast(
        &self,
        subscribers: &[(String, Option<String>)],
        message: &str,
    ) -> BroadcastResponse {
        let _ = self.send(message).await; // owner
        let mut resp = BroadcastResponse::default();
        for (id, username) in subscribers {
            if id == &self.chat_id {
                continue;
            }
            let label = username.as_deref().unwrap_or("unknown");
            match self.send_to_classified(id, message).await {
                Ok(()) => resp.sent.push(id.clone()),
                Err(SendError::Permanent(body)) => {
                    tracing::debug!(chat_id = %id, username = label, body = %body, "Permanent Telegram failure");
                    resp.failed.push(id.clone());
                }
                Err(SendError::Transient(body)) => {
                    tracing::warn!(chat_id = %id, username = label, err = %body, "Transient send failure (kept)");
                }
            }
        }
        resp
    }

    /// POST a JSON body to a Bot API method; returns the parsed JSON on success.
    async fn post_card(
        &self,
        method: &str,
        body: &serde_json::Value,
    ) -> std::result::Result<serde_json::Value, SendError> {
        let url = format!("https://api.telegram.org/bot{}/{method}", self.bot_token);
        let resp = self
            .client
            .post(&url)
            .json(body)
            .send()
            .await
            .map_err(|e| SendError::Transient(e.to_string()))?;
        let ok = resp.status().is_success();
        let text = resp.text().await.unwrap_or_default();
        if !ok {
            let code = serde_json::from_str::<serde_json::Value>(&text)
                .ok()
                .and_then(|v| v["error_code"].as_i64());
            return Err(classify_telegram_error(code, &text));
        }
        serde_json::from_str(&text).map_err(|e| SendError::Transient(format!("bad JSON: {e}")))
    }

    /// Send one card (HTML text + footer + optional keyboard); returns its message_id.
    pub async fn send_card(
        &self,
        chat_id: &str,
        screen: &Screen,
        reply_to: Option<i64>,
    ) -> std::result::Result<i64, SendError> {
        let mut body = card_body(chat_id, screen);
        if let Some(id) = reply_to {
            body["reply_parameters"] =
                serde_json::json!({"message_id": id, "allow_sending_without_reply": true});
        }
        let json = self.post_card("sendMessage", &body).await?;
        json["result"]["message_id"]
            .as_i64()
            .ok_or_else(|| SendError::Transient(format!("missing message_id in response: {json}")))
    }

    /// Edit a card in place. "message is not modified" counts as success.
    pub async fn edit_card(
        &self,
        chat_id: &str,
        message_id: i64,
        screen: &Screen,
    ) -> std::result::Result<(), SendError> {
        let mut body = card_body(chat_id, screen);
        body["message_id"] = serde_json::json!(message_id);
        match self.post_card("editMessageText", &body).await {
            Ok(_) => Ok(()),
            Err(SendError::Permanent(b)) if is_not_modified(&b) => Ok(()),
            Err(e) => Err(e),
        }
    }

    /// Send a per-viewer card to the owner first, then each subscriber (skipping
    /// the owner chat), paced at 40 ms between sends.
    pub async fn broadcast_card(
        &self,
        subscribers: &[(String, Option<String>)],
        render: impl Fn(&Viewer) -> Screen,
    ) -> CardBroadcast {
        let mut resp = CardBroadcast::default();
        let owner = Viewer {
            chat_id: self.chat_id.clone(),
            is_owner: true,
        };
        match self.send_card(&self.chat_id, &render(&owner), None).await {
            Ok(mid) => resp.delivered.push((self.chat_id.clone(), mid)),
            Err(e) => tracing::warn!(err = %e, "Owner card send failed"),
        }
        for (id, username) in subscribers {
            if id == &self.chat_id {
                continue;
            }
            tokio::time::sleep(std::time::Duration::from_millis(40)).await;
            let label = username.as_deref().unwrap_or("unknown");
            let viewer = Viewer {
                chat_id: id.clone(),
                is_owner: false,
            };
            match self.send_card(id, &render(&viewer), None).await {
                Ok(mid) => resp.delivered.push((id.clone(), mid)),
                Err(SendError::Permanent(body)) => {
                    tracing::debug!(chat_id = %id, username = label, body = %body, "Permanent Telegram failure");
                    resp.failed.push(id.clone());
                }
                Err(SendError::Transient(body)) => {
                    tracing::warn!(chat_id = %id, username = label, err = %body, "Transient card send failure (kept)");
                }
            }
        }
        resp
    }

    /// Send to one chat, returning a typed error that says whether the failure
    /// is permanent (prune the chat) or transient (keep it).
    async fn send_to_classified(
        &self,
        chat_id: &str,
        message: &str,
    ) -> std::result::Result<(), SendError> {
        let url = format!("https://api.telegram.org/bot{}/sendMessage", self.bot_token);
        let chunks = split_message(message, 4096 - FOOTER.len());

        for (i, chunk) in chunks.iter().enumerate() {
            let text = if i == chunks.len() - 1 {
                format!("{chunk}{FOOTER}")
            } else {
                chunk.to_string()
            };
            let resp = match self
                .client
                .post(&url)
                .json(&SendMessagePayload {
                    chat_id,
                    text: &text,
                    parse_mode: "HTML",
                    disable_web_page_preview: true,
                })
                .send()
                .await
            {
                Ok(r) => r,
                Err(e) => return Err(SendError::Transient(e.to_string())),
            };
            if !resp.status().is_success() {
                let body = resp.text().await.unwrap_or_default();
                let code = serde_json::from_str::<serde_json::Value>(&body)
                    .ok()
                    .and_then(|v| v["error_code"].as_i64());
                return Err(classify_telegram_error(code, &body));
            }
        }
        Ok(())
    }

    pub async fn send_to(&self, chat_id: &str, message: &str) -> Result<()> {
        let url = format!("https://api.telegram.org/bot{}/sendMessage", self.bot_token);
        let chunks = split_message(message, 4096 - FOOTER.len());

        for (i, chunk) in chunks.iter().enumerate() {
            let text = if i == chunks.len() - 1 {
                format!("{chunk}{FOOTER}")
            } else {
                chunk.to_string()
            };

            let resp = self
                .client
                .post(&url)
                .json(&SendMessagePayload {
                    chat_id,
                    text: &text,
                    parse_mode: "HTML",
                    disable_web_page_preview: true,
                })
                .send()
                .await
                .context("failed to send telegram message")?;

            if !resp.status().is_success() {
                let body = resp.text().await.unwrap_or_default();
                tracing::warn!(chat_id = chat_id, body = body, "Telegram send failed");
                anyhow::bail!("Telegram API error: {body}");
            }
        }

        let preview = message.chars().take(60).collect::<String>();
        tracing::info!(chat_id = chat_id, len = message.len(), preview = %preview, "Telegram message sent");
        Ok(())
    }

    /// Send a GIF animation to a chat.
    pub async fn send_animation(&self, chat_id: &str, gif_url: &str) -> Result<()> {
        self.send_animation_reply(chat_id, gif_url, None).await
    }

    /// Send a GIF, optionally as a reply to `reply_to`.
    pub async fn send_animation_reply(
        &self,
        chat_id: &str,
        gif_url: &str,
        reply_to: Option<i64>,
    ) -> Result<()> {
        let url = format!(
            "https://api.telegram.org/bot{}/sendAnimation",
            self.bot_token
        );
        let form = reqwest::multipart::Form::new()
            .text("chat_id", chat_id.to_string())
            .text("animation", gif_url.to_string());
        let form = match reply_to {
            Some(id) => form.text(
                "reply_parameters",
                serde_json::json!({"message_id": id, "allow_sending_without_reply": true})
                    .to_string(),
            ),
            None => form,
        };
        let resp = self
            .client
            .post(&url)
            .multipart(form)
            .send()
            .await
            .context("failed to send telegram animation")?;
        if !resp.status().is_success() {
            let body = resp.text().await.unwrap_or_default();
            tracing::warn!(chat_id, body, "Telegram sendAnimation failed");
        }
        Ok(())
    }

    /// Send a GIF to owner + all subscribers.
    pub async fn broadcast_animation(
        &self,
        subscribers: &[(String, Option<String>)],
        gif_url: &str,
    ) {
        let _ = self.send_animation(&self.chat_id, gif_url).await;
        for (id, _) in subscribers {
            if id != &self.chat_id {
                let _ = self.send_animation(id, gif_url).await;
            }
        }
    }

    /// Long-poll for updates (commands and button taps). Blocks up to ~25 s
    /// server-side. On error, sleeps 3 s and returns empty.
    pub async fn poll_updates(&self) -> Vec<Update> {
        let offset = self.last_update_id.load(Ordering::Relaxed);
        let url = format!("https://api.telegram.org/bot{}/getUpdates", self.bot_token);
        let body = serde_json::json!({
            "offset": offset + 1,
            "timeout": 25,
            "allowed_updates": ["message", "callback_query"],
        });

        let result = async {
            let resp = self
                .client
                .post(&url)
                .json(&body)
                .timeout(std::time::Duration::from_secs(35))
                .send()
                .await?;
            resp.json::<serde_json::Value>().await
        }
        .await;

        match result {
            Ok(json) if !poll_response_ok(&json) => {
                tracing::warn!(
                    error_code = json["error_code"].as_i64(),
                    description = json["description"].as_str(),
                    "Telegram getUpdates returned ok=false"
                );
                tokio::time::sleep(std::time::Duration::from_secs(3)).await;
                vec![]
            }
            Ok(json) => {
                for id in orphan_callback_ids(&json) {
                    if let Err(e) = self
                        .answer_callback(&id, Some("This button is outdated — /start"))
                        .await
                    {
                        tracing::warn!(err = format!("{e:#}"), "Failed to answer orphan callback");
                    }
                }
                let (updates, max_id) = parse_updates(&json);
                if let Some(id) = max_id {
                    self.last_update_id.fetch_max(id, Ordering::Relaxed);
                }
                updates
            }
            Err(e) => {
                tracing::debug!(err = format!("{e:#}"), "Telegram poll failed");
                tokio::time::sleep(std::time::Duration::from_secs(3)).await;
                vec![]
            }
        }
    }

    /// Acknowledge a button tap, optionally showing a toast.
    pub async fn answer_callback(&self, callback_id: &str, toast: Option<&str>) -> Result<()> {
        let mut body = serde_json::json!({ "callback_query_id": callback_id });
        if let Some(t) = toast {
            body["text"] = serde_json::json!(t);
        }
        self.post_card("answerCallbackQuery", &body)
            .await
            .map(|_| ())
            .map_err(|e| anyhow::anyhow!("answerCallbackQuery failed: {e}"))
    }

    /// Register the `/` command menu: `commands` for everyone, and
    /// `commands + owner_only` for the owner chat (skipped when `owner_only` is empty).
    pub async fn set_commands(
        &self,
        commands: &[(&str, &str)],
        owner_only: &[(&str, &str)],
    ) -> Result<()> {
        self.post_card("setMyCommands", &commands_payload(commands, None))
            .await
            .map_err(|e| anyhow::anyhow!("setMyCommands failed: {e}"))?;
        if !owner_only.is_empty() {
            let all: Vec<(&str, &str)> = commands.iter().chain(owner_only).copied().collect();
            self.post_card(
                "setMyCommands",
                &commands_payload(&all, Some(&self.chat_id)),
            )
            .await
            .map_err(|e| anyhow::anyhow!("setMyCommands (owner) failed: {e}"))?;
        }
        Ok(())
    }

    /// Set the bot's long description and short (profile) description.
    pub async fn set_descriptions(&self, description: &str, short: &str) -> Result<()> {
        self.post_card(
            "setMyDescription",
            &serde_json::json!({ "description": description }),
        )
        .await
        .map_err(|e| anyhow::anyhow!("setMyDescription failed: {e}"))?;
        self.post_card(
            "setMyShortDescription",
            &serde_json::json!({ "short_description": short }),
        )
        .await
        .map_err(|e| anyhow::anyhow!("setMyShortDescription failed: {e}"))?;
        Ok(())
    }

    /// True when both the chat and the tapping user are the owner.
    pub fn is_owner_tap(&self, chat_id: &str, from_id: &str) -> bool {
        chat_id == self.chat_id && from_id == self.chat_id
    }
}

/// Build a `setMyCommands` body; `scope_chat` limits it to one chat.
pub(crate) fn commands_payload(
    commands: &[(&str, &str)],
    scope_chat: Option<&str>,
) -> serde_json::Value {
    let list: Vec<_> = commands
        .iter()
        .map(|(c, d)| serde_json::json!({ "command": c, "description": d }))
        .collect();
    let mut body = serde_json::json!({ "commands": list });
    if let Some(chat) = scope_chat {
        body["scope"] = serde_json::json!({ "type": "chat", "chat_id": chat });
    }
    body
}

/// True when a Bot API response body reports success.
fn poll_response_ok(json: &serde_json::Value) -> bool {
    json["ok"].as_bool() == Some(true)
}

/// Split `text` into chunks of at most `max_chars` characters, breaking at
/// newline boundaries where possible. Each chunk is guaranteed ≤ `max_chars`.
///
/// Invariant: splitting happens only on `\n`, so every formatter must close
/// its HTML tags within a single line (no tag may span a newline), or a chunk
/// boundary could leave a tag open. A single line longer than `max_chars` is
/// hard-split and may break a tag.
fn split_message(text: &str, max_chars: usize) -> Vec<String> {
    if text.chars().count() <= max_chars {
        return vec![text.to_string()];
    }

    let mut chunks = Vec::new();
    let mut current = String::new();

    for line in text.split('\n') {
        let line_with_newline = if current.is_empty() {
            line.to_string()
        } else {
            format!("\n{line}")
        };

        if current.chars().count() + line_with_newline.chars().count() > max_chars {
            if !current.is_empty() {
                chunks.push(current.clone());
                current.clear();
            }
            // Line itself may exceed limit — hard-split by chars
            let mut remaining = line;
            while !remaining.is_empty() {
                let take: String = remaining.chars().take(max_chars).collect();
                let byte_len = take.len();
                chunks.push(take);
                remaining = &remaining[byte_len..];
            }
        } else {
            current.push_str(&line_with_newline);
        }
    }

    if !current.is_empty() {
        chunks.push(current);
    }

    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_classify_blocked_is_permanent() {
        let body = r#"{"ok":false,"error_code":403,"description":"Forbidden: bot was blocked by the user"}"#;
        assert!(matches!(
            classify_telegram_error(Some(403), body),
            SendError::Permanent(_)
        ));
    }

    #[test]
    fn test_classify_chat_not_found_is_permanent() {
        let body = r#"{"ok":false,"error_code":400,"description":"Bad Request: chat not found"}"#;
        assert!(matches!(
            classify_telegram_error(Some(400), body),
            SendError::Permanent(_)
        ));
    }

    #[test]
    fn test_classify_rate_limit_is_transient() {
        let body = r#"{"ok":false,"error_code":429,"description":"Too Many Requests"}"#;
        assert!(matches!(
            classify_telegram_error(Some(429), body),
            SendError::Transient(_)
        ));
    }

    #[test]
    fn test_classify_unknown_is_transient() {
        assert!(matches!(
            classify_telegram_error(None, "network error"),
            SendError::Transient(_)
        ));
    }

    #[test]
    fn test_split_short_message_unchanged() {
        let msg = "Hello world";
        let chunks = split_message(msg, 100);
        assert_eq!(chunks, vec!["Hello world"]);
    }

    #[test]
    fn test_split_at_newline_boundary() {
        let msg = "line one\nline two\nline three";
        // limit forces split after "line one"
        let chunks = split_message(msg, 10);
        assert!(chunks.iter().all(|c| c.chars().count() <= 10));
        // recombined content equals original
        assert_eq!(chunks.join("\n"), msg);
    }

    #[test]
    fn test_split_preserves_all_content() {
        let msg = (0..100)
            .map(|i| format!("Line {i}: some content here"))
            .collect::<Vec<_>>()
            .join("\n");
        let chunks = split_message(&msg, 200);
        assert!(chunks.iter().all(|c| c.chars().count() <= 200));
        assert_eq!(chunks.join("\n"), msg);
    }

    #[test]
    fn test_split_never_splits_inside_a_tag() {
        let msg = "<b>bold</b> line\n".repeat(300);
        assert!(msg.chars().count() > 4000);
        let chunks = split_message(&msg, 4000);
        assert!(chunks.len() > 1);
        for c in &chunks {
            assert_eq!(c.matches("<b>").count(), c.matches("</b>").count(), "{c}");
        }
    }

    #[test]
    fn test_split_exact_limit_no_split() {
        let msg = "abcde";
        let chunks = split_message(msg, 5);
        assert_eq!(chunks, vec!["abcde"]);
    }

    #[test]
    fn test_classify_parse_error_is_transient() {
        let body = r#"{"ok":false,"error_code":400,"description":"Bad Request: can't parse entities: Unsupported start tag \"x\" at byte offset 3"}"#;
        assert!(matches!(
            classify_telegram_error(Some(400), body),
            SendError::Transient(_)
        ));
    }

    #[test]
    fn card_text_cut_inside_tag_leaves_no_unclosed_tag() {
        let budget = TELEGRAM_MAX_CHARS - FOOTER.chars().count();
        let text = format!(
            "{}{}",
            "x".repeat(budget - 1 - 5),
            r#"<a href="https://x">link</a>"#.repeat(5)
        );
        let t = card_text(&text);
        let body = t.strip_suffix(FOOTER).unwrap();
        assert!(body.ends_with('…'));
        assert!(!body.contains('<'), "{body}");
        let amp = format!("{}&amp;&amp;&amp;", "x".repeat(budget - 1 - 2));
        let t = card_text(&amp);
        assert!(!t.strip_suffix(FOOTER).unwrap().contains('&'));
    }

    #[test]
    fn classify_narrowed_400s() {
        let bad_button = r#"{"ok":false,"error_code":400,"description":"Bad Request: BUTTON_DATA_INVALID"}"#;
        assert!(matches!(
            classify_telegram_error(Some(400), bad_button),
            SendError::Transient(_)
        ));
        let gone = r#"{"ok":false,"error_code":400,"description":"Bad Request: Chat Not Found"}"#;
        assert!(matches!(
            classify_telegram_error(Some(400), gone),
            SendError::Permanent(_)
        ));
        let deact = r#"{"ok":false,"error_code":400,"description":"Bad Request: PEER_ID_INVALID"}"#;
        assert!(matches!(
            classify_telegram_error(Some(400), deact),
            SendError::Permanent(_)
        ));
        assert!(matches!(
            classify_telegram_error(Some(403), "Forbidden: whatever"),
            SendError::Permanent(_)
        ));
    }

    #[test]
    fn card_text_truncates_at_line_boundary() {
        // Vary the offset so the raw cut lands at every position of the line.
        for pad in 0..20 {
            let text = format!("{}{}", "p".repeat(pad), "<code>x</code> line\n".repeat(400));
            assert!(text.chars().count() > TELEGRAM_MAX_CHARS);
            let t = card_text(&text);
            assert_eq!(
                t.matches("<code>").count(),
                t.matches("</code>").count(),
                "pad {pad}"
            );
            assert!(t.chars().count() <= TELEGRAM_MAX_CHARS);
            assert!(t.contains("…"));
        }
    }

    #[test]
    fn not_modified_detected() {
        let b = r#"{"ok":false,"error_code":400,"description":"Bad Request: message is not modified: specified new message content and reply markup are exactly the same"}"#;
        assert!(is_not_modified(b));
        let c = r#"{"ok":false,"error_code":400,"description":"Bad Request: chat not found"}"#;
        assert!(!is_not_modified(c));
    }

    #[test]
    fn card_text_truncates_with_ellipsis_and_footer() {
        let long = "x".repeat(5000);
        let t = card_text(&long);
        assert_eq!(t.chars().count(), 4096);
        assert!(t.ends_with(FOOTER));
        assert!(t.trim_end_matches(FOOTER).ends_with('…'));
        let short = card_text("hi");
        assert_eq!(short, format!("hi{FOOTER}"));
    }

    #[test]
    fn commands_payload_default_and_chat_scope() {
        let p = commands_payload(&[("stats", "Portfolio")], None);
        assert_eq!(
            p,
            serde_json::json!({"commands":[{"command":"stats","description":"Portfolio"}]})
        );
        let p = commands_payload(&[("stats", "Portfolio")], Some("42"));
        assert_eq!(
            p["scope"],
            serde_json::json!({"type":"chat","chat_id":"42"})
        );
        assert_eq!(p["commands"][0]["command"], "stats");
    }

    #[test]
    fn owner_chat_id_returned() {
        let n = TelegramNotifier::new("t", "42", BotKind::Trading);
        assert_eq!(n.owner_chat_id(), "42");
    }

    #[test]
    fn owner_tap_requires_both_ids() {
        let n = TelegramNotifier::new("t", "42", BotKind::Trading);
        assert!(n.is_owner_tap("42", "42"));
        assert!(!n.is_owner_tap("42", "7"));
        assert!(!n.is_owner_tap("7", "42"));
    }

    #[test]
    fn poll_response_ok_detects_telegram_errors() {
        let conflict = serde_json::json!({"ok": false, "error_code": 409,
            "description": "Conflict: terminated by other getUpdates request"});
        assert!(!poll_response_ok(&conflict));
        assert!(poll_response_ok(
            &serde_json::json!({"ok": true, "result": []})
        ));
    }
}
