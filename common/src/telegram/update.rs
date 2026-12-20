//! Parsing of Telegram `getUpdates` responses into typed updates.

/// An incoming update the bots care about.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Update {
    /// A `/command` text message.
    Command {
        chat_id: String,
        cmd: String,
        username: Option<String>,
        first_name: Option<String>,
        text: String,
    },
    /// A text message that is not a command.
    Text {
        chat_id: String,
        from_id: String,
        text: String,
        /// Sent as a reply to another message.
        is_reply: bool,
    },
    /// An inline-button tap (`callback_query`).
    Tap {
        callback_id: String,
        chat_id: String,
        from_id: String,
        message_id: i64,
        data: String,
    },
}

/// Parse a `getUpdates` response into updates plus the largest `update_id` seen
/// (including updates that were ignored), so the caller can advance its offset.
pub fn parse_updates(json: &serde_json::Value) -> (Vec<Update>, Option<i64>) {
    let mut out = Vec::new();
    let mut max_id: Option<i64> = None;

    let Some(updates) = json["result"].as_array() else {
        return (out, None);
    };

    for update in updates {
        if let Some(id) = update["update_id"].as_i64() {
            max_id = Some(max_id.map_or(id, |m| m.max(id)));
        }
        if let Some(u) = parse_message(&update["message"]) {
            out.push(u);
        } else if let Some(u) = parse_tap(&update["callback_query"]) {
            out.push(u);
        }
    }

    (out, max_id)
}

/// Ids of `callback_query` updates that cannot become a `Tap` (no message or no
/// data). They still need answering so the client's spinner stops.
pub fn orphan_callback_ids(json: &serde_json::Value) -> Vec<String> {
    json["result"]
        .as_array()
        .map(|updates| {
            updates
                .iter()
                .filter(|u| u["callback_query"].is_object())
                .filter(|u| parse_tap(&u["callback_query"]).is_none())
                .filter_map(|u| u["callback_query"]["id"].as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn parse_message(msg: &serde_json::Value) -> Option<Update> {
    let text = msg["text"].as_str()?;
    let chat_id = msg["chat"]["id"].as_i64()?.to_string();
    let Some(cmd) = text.strip_prefix('/') else {
        return Some(Update::Text {
            chat_id,
            from_id: msg["from"]["id"].as_i64()?.to_string(),
            text: text.to_string(),
            is_reply: msg["reply_to_message"].is_object(),
        });
    };
    let cmd = cmd.split_whitespace().next().unwrap_or("");
    // Strip @bot_name suffix (e.g. /stats@MyBot)
    let cmd = cmd.split('@').next().unwrap_or(cmd);
    if cmd.is_empty() {
        return None;
    }
    Some(Update::Command {
        chat_id,
        cmd: cmd.to_lowercase(),
        username: msg["from"]["username"].as_str().map(str::to_string),
        first_name: msg["from"]["first_name"].as_str().map(str::to_string),
        text: text.to_string(),
    })
}

fn parse_tap(cq: &serde_json::Value) -> Option<Update> {
    let callback_id = cq["id"].as_str()?.to_string();
    let from_id = cq["from"]["id"].as_i64()?.to_string();
    // Taps on inaccessible/old messages carry no chat; skip those.
    let chat_id = cq["message"]["chat"]["id"].as_i64()?.to_string();
    let message_id = cq["message"]["message_id"].as_i64()?;
    let data = cq["data"].as_str()?.to_string();
    Some(Update::Tap {
        callback_id,
        chat_id,
        from_id,
        message_id,
        data,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn plain_text_becomes_text_with_reply_flag() {
        let msg = |reply: bool| {
            let mut m = json!({"chat": {"id": 42}, "from": {"id": 7}, "text": "0xabc"});
            if reply {
                m["reply_to_message"] = json!({"message_id": 1});
            }
            json!({"result": [{"update_id": 1, "message": m}]})
        };
        for is_reply in [true, false] {
            let want = Update::Text {
                chat_id: "42".into(),
                from_id: "7".into(),
                text: "0xabc".into(),
                is_reply,
            };
            assert_eq!(parse_updates(&msg(is_reply)).0, vec![want]);
        }
    }

    #[test]
    fn parses_command_tap_and_ignores_plain_text() {
        let fixture = json!({"ok": true, "result": [
            {"update_id": 100, "message": {
                "chat": {"id": 42}, "text": "/Stats@MyBot extra",
                "from": {"username": "bob", "first_name": "Bob"}}},
            {"update_id": 102, "callback_query": {
                "id": "cb1", "from": {"id": 42}, "data": "v1:home",
                "message": {"message_id": 7, "chat": {"id": 42}}}},
            {"update_id": 101, "message": {"chat": {"id": 42}, "text": "hello"}},
            {"update_id": 103, "callback_query": {
                "id": "orphan1", "from": {"id": 42}, "data": "v1:home"}},
        ]});
        assert_eq!(orphan_callback_ids(&fixture), vec!["orphan1".to_string()]);
        let (updates, max_id) = parse_updates(&fixture);
        assert_eq!(max_id, Some(103));
        assert_eq!(
            updates,
            vec![
                Update::Command {
                    chat_id: "42".into(),
                    cmd: "stats".into(),
                    username: Some("bob".into()),
                    first_name: Some("Bob".into()),
                    text: "/Stats@MyBot extra".into(),
                },
                Update::Tap {
                    callback_id: "cb1".into(),
                    chat_id: "42".into(),
                    from_id: "42".into(),
                    message_id: 7,
                    data: "v1:home".into(),
                },
            ]
        );
    }

    #[test]
    fn empty_or_malformed_result_yields_nothing() {
        assert_eq!(
            parse_updates(&json!({"ok": true, "result": []})),
            (vec![], None)
        );
        assert_eq!(parse_updates(&json!({"ok": false})), (vec![], None));
    }
}
