//! Telegram command and tap dispatch.

use polymarket_common::telegram::html;
use polymarket_common::telegram::screen::Viewer;

use super::notifier::TelegramNotifier;
use super::routes::Route;
use super::screens::{BetMissing, ScreenCtx, render};

/// Map a typed command to the screen it opens; `None` for unknown commands.
pub fn command_route(cmd: &str) -> Option<Route> {
    match cmd {
        "start" | "help" => Some(Route::Home),
        "stats" => Some(Route::Portfolio),
        "open" => Some(Route::Open { page: 0 }),
        "brier" => Some(Route::Model),
        "health" => Some(Route::Health),
        _ => None,
    }
}

/// Plain-text reply for a command that has no screen.
pub fn unknown_reply(cmd: &str) -> String {
    format!("❓ Unknown command: /{}\nTry /help", html::escape(cmd))
}

const OUTDATED: &str = "This button is outdated — /start";

async fn toast(notifier: &TelegramNotifier, callback_id: &str, text: Option<&str>) {
    if let Err(e) = notifier.answer_callback(callback_id, text).await {
        tracing::warn!(err = format!("{e:#}"), "Failed to answer callback");
    }
}

/// Handle one button tap: parse, gate owner routes, re-render the message in place.
pub async fn handle_tap(
    notifier: &TelegramNotifier,
    ctx: &ScreenCtx<'_>,
    callback_id: &str,
    chat_id: &str,
    from_id: &str,
    message_id: i64,
    data: &str,
) {
    let Some(route) = Route::parse(data) else {
        return toast(notifier, callback_id, Some(OUTDATED)).await;
    };
    let is_owner = notifier.is_owner_tap(chat_id, from_id);
    if route.is_owner_only() && !is_owner {
        return toast(notifier, callback_id, Some("🔒 Owner only")).await;
    }
    // Task 9 replaces these placeholders with real screens.
    if matches!(
        route,
        Route::Pause { .. } | Route::Resume { .. } | Route::Subscribers
    ) {
        return toast(notifier, callback_id, Some("Coming soon")).await;
    }
    let viewer = Viewer {
        chat_id: chat_id.to_string(),
        is_owner,
    };
    match render(&route, &viewer, ctx).await {
        Ok(screen) => {
            if let Err(e) = notifier.edit_card(chat_id, message_id, &screen).await {
                tracing::warn!(err = format!("{e:#}"), "Failed to edit card on tap");
                return toast(notifier, callback_id, Some("⚠️ Something went wrong")).await;
            }
            toast(notifier, callback_id, None).await;
        }
        Err(e) if e.is::<BetMissing>() => {
            toast(notifier, callback_id, Some("This bet no longer exists")).await;
        }
        Err(e) => {
            tracing::warn!(err = format!("{e:#}"), "Failed to render screen");
            toast(notifier, callback_id, Some("⚠️ Something went wrong")).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commands_map_to_routes() {
        assert_eq!(command_route("start"), Some(Route::Home));
        assert_eq!(command_route("help"), Some(Route::Home));
        assert_eq!(command_route("stats"), Some(Route::Portfolio));
        assert_eq!(command_route("open"), Some(Route::Open { page: 0 }));
        assert_eq!(command_route("brier"), Some(Route::Model));
        assert_eq!(command_route("health"), Some(Route::Health));
        assert_eq!(command_route("nope"), None);
    }

    #[test]
    fn unknown_reply_escapes() {
        assert!(unknown_reply("<b>").contains("&lt;b&gt;"));
    }
}
