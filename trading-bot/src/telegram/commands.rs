//! Telegram command and tap dispatch.

use polymarket_common::runtime;
use polymarket_common::telegram::command;
use polymarket_common::telegram::html;
use polymarket_common::telegram::screen::Viewer;
use polymarket_common::telegram::update::Update;
use strum::{EnumIter, EnumMessage, EnumString, IntoEnumIterator, IntoStaticStr};

use super::notifier::TelegramNotifier;
use super::routes::Route;
use super::screens::{BetMissing, render};
use crate::state::AppState;

/// Every command the bot answers, in menu order; the message is its menu description.
#[derive(Debug, Clone, Copy, PartialEq, Eq, EnumIter, EnumMessage, EnumString, IntoStaticStr)]
#[strum(serialize_all = "lowercase")]
pub enum Command {
    #[strum(message = "Main menu")]
    Start,
    #[strum(message = "Portfolio statistics")]
    Stats,
    #[strum(message = "Open positions")]
    Open,
    #[strum(message = "Model calibration (Brier)")]
    Brier,
    #[strum(message = "Bot health")]
    Health,
    #[strum(message = "Help")]
    Help,
}

impl Command {
    /// The screen this command opens.
    fn route(self) -> Route {
        match self {
            Self::Start | Self::Help => Route::Home,
            Self::Stats => Route::Portfolio,
            Self::Open => Route::Open { page: 0 },
            Self::Brier => Route::Model,
            Self::Health => Route::Health,
        }
    }

    /// Entries for Telegram's `/` menu.
    pub fn menu() -> Vec<(&'static str, &'static str)> {
        command::menu(Self::iter())
    }

    /// `"/stats, /open, …"`: the commands that lead away from the home screen.
    pub fn shortcuts() -> String {
        command::slash_list(Self::iter().filter(|c| c.route() != Route::Home))
    }
}

/// Plain-text reply for a command that has no screen.
pub fn unknown_reply(cmd: &str) -> String {
    format!("❓ Unknown command: /{}\nTry /help", html::escape(cmd))
}

/// Owner gate for a tapped route: `Err(toast)` when a non-owner taps an owner-only route.
pub fn gate(route: &Route, is_owner: bool) -> Result<(), &'static str> {
    if route.is_owner_only() && !is_owner {
        Err("🔒 Owner only")
    } else {
        Ok(())
    }
}

const OUTDATED: &str = "This button is outdated — /start";

async fn toast(notifier: &TelegramNotifier, callback_id: &str, text: Option<&str>) {
    if let Err(e) = notifier.answer_callback(callback_id, text).await {
        tracing::warn!(err = format!("{e:#}"), "Failed to answer callback");
    }
}

/// Answer one Telegram update. Plain text messages are ignored.
pub async fn handle_update(state: &AppState, update: Update) {
    match update {
        Update::Command { chat_id, cmd, .. } => {
            if let Ok(command) = cmd.parse::<Command>() {
                let viewer = Viewer {
                    is_owner: state.notifier.is_owner(&chat_id),
                    chat_id: chat_id.clone(),
                };
                let screen = render(&command.route(), &viewer, state).await;
                runtime::reply_screen(&state.notifier, &chat_id, screen).await;
            } else {
                runtime::reply_text(&state.notifier, &chat_id, &unknown_reply(&cmd)).await;
            }
        }
        Update::Text { .. } => {}
        Update::Tap {
            callback_id,
            chat_id,
            from_id,
            message_id,
            data,
        } => handle_tap(state, &callback_id, &chat_id, &from_id, message_id, &data).await,
    }
}

/// Handle one button tap: parse, gate owner routes, re-render the message in place.
pub async fn handle_tap(
    state: &AppState,
    callback_id: &str,
    chat_id: &str,
    from_id: &str,
    message_id: i64,
    data: &str,
) {
    let notifier = state.notifier.as_ref();
    let Some(route) = Route::parse(data) else {
        return toast(notifier, callback_id, Some(OUTDATED)).await;
    };
    let is_owner = notifier.is_owner_tap(chat_id, from_id);
    if let Err(msg) = gate(&route, is_owner) {
        return toast(notifier, callback_id, Some(msg)).await;
    }
    // Owner-only state changes happen here, then the Admin screen is rendered.
    let mut done_toast: Option<String> = None;
    let mut route = route;
    match &route {
        Route::Pause {
            strategy,
            confirm: true,
        }
        | Route::Resume { strategy } => {
            let paused = matches!(route, Route::Pause { .. });
            if !state.strategies.iter().any(|p| &p.name == strategy) {
                return toast(notifier, callback_id, Some(OUTDATED)).await;
            }
            if let Err(e) = state.portfolio.set_strategy_paused(strategy, paused).await {
                tracing::warn!(err = format!("{e:#}"), "Failed to set strategy pause");
                return toast(notifier, callback_id, Some("⚠️ Something went wrong")).await;
            }
            tracing::info!(strategy = %strategy, paused, "Strategy pause changed");
            done_toast = Some(if paused {
                format!("⏸ {strategy} paused")
            } else {
                format!("▶ {strategy} resumed")
            });
            route = Route::Admin;
        }
        _ => {}
    }
    let viewer = Viewer {
        chat_id: chat_id.to_string(),
        is_owner,
    };
    match render(&route, &viewer, state).await {
        Ok(screen) => {
            if let Err(e) = notifier.edit_card(chat_id, message_id, &screen).await {
                tracing::warn!(err = format!("{e:#}"), "Failed to edit card on tap");
                return toast(notifier, callback_id, Some("⚠️ Something went wrong")).await;
            }
            toast(notifier, callback_id, done_toast.as_deref()).await;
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
        let route = |cmd: &str| cmd.parse::<Command>().ok().map(Command::route);
        assert_eq!(route("start"), Some(Route::Home));
        assert_eq!(route("help"), Some(Route::Home));
        assert_eq!(route("stats"), Some(Route::Portfolio));
        assert_eq!(route("open"), Some(Route::Open { page: 0 }));
        assert_eq!(route("brier"), Some(Route::Model));
        assert_eq!(route("health"), Some(Route::Health));
        assert_eq!(route("nope"), None);
    }

    #[test]
    fn menu_lists_every_command() {
        assert_eq!(
            Command::menu(),
            [
                ("start", "Main menu"),
                ("stats", "Portfolio statistics"),
                ("open", "Open positions"),
                ("brier", "Model calibration (Brier)"),
                ("health", "Bot health"),
                ("help", "Help"),
            ]
        );
    }

    #[test]
    fn shortcuts_skip_home_commands() {
        assert_eq!(Command::shortcuts(), "/stats, /open, /brier, /health");
    }

    #[test]
    fn gate_refuses_non_owner_on_owner_routes() {
        let forged = Route::parse("v1:pause:aggressive:c").unwrap();
        assert_eq!(gate(&forged, false), Err("🔒 Owner only"));
        assert_eq!(gate(&forged, true), Ok(()));
        assert_eq!(gate(&Route::Admin, false), Err("🔒 Owner only"));
        assert_eq!(gate(&Route::Home, false), Ok(()));
    }

    #[test]
    fn unknown_reply_escapes() {
        assert!(unknown_reply("<b>").contains("&lt;b&gt;"));
    }
}
