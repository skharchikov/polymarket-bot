//! Telegram command dispatch for the copy-trading bot.

use super::routes::Route;
use super::screens::{BetMissing, ScreenCtx, render};
use crate::cycles::copy_trade::COPY_TRADER_STARTING_BANKROLL;
use crate::scanner::copy_trader::{
    fetch_leaderboard, fetch_trader_stats, fetch_trader_username, format_multi_leaderboard,
    refresh_followed_trader_stats,
};
use crate::scanner::leaderboard_cache::Period;
use crate::state::AppState;
use polymarket_common::telegram::html;
use polymarket_common::telegram::screen::Viewer;

/// Map a typed command to the screen it opens; `None` for commands that stay text.
pub fn command_route(cmd: &str) -> Option<Route> {
    match cmd {
        "start" | "help" => Some(Route::Home),
        "stats" => Some(Route::Stats),
        "copy" => Some(Route::Copies { page: 0 }),
        "traders" => Some(Route::Traders),
        "leaderboard" => Some(Route::Leaderboard(Period::Day)),
        _ => None,
    }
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
const FAILED: &str = "⚠️ Something went wrong";
const TOAST_MAX: usize = 200;

/// Plain-text form of an HTML line for a toast: tags removed, entities decoded, capped.
pub fn strip_tags(s: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for c in s.chars() {
        match c {
            '<' => in_tag = true,
            '>' if in_tag => in_tag = false,
            _ if !in_tag => out.push(c),
            _ => {}
        }
    }
    let out = out
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&amp;", "&");
    out.chars().take(TOAST_MAX).collect()
}

async fn toast(
    notifier: &crate::telegram::notifier::TelegramNotifier,
    id: &str,
    text: Option<&str>,
) {
    if let Err(e) = notifier.answer_callback(id, text).await {
        tracing::warn!(err = format!("{e:#}"), "Failed to answer callback");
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
    // Owner-only state changes happen here, then the trader card is rendered.
    let mut done_toast: Option<String> = None;
    match &route {
        Route::Follow { wallet, .. } => match follow_trader(state, wallet).await {
            Ok(msg) => done_toast = Some(strip_tags(&msg)),
            Err(e) => {
                tracing::warn!(err = format!("{e:#}"), "Follow from tap failed");
                return toast(notifier, callback_id, Some(FAILED)).await;
            }
        },
        Route::Unfollow {
            wallet,
            confirm: true,
            ..
        } => match unfollow_trader(state, wallet).await {
            Ok(msg) => done_toast = Some(strip_tags(&msg)),
            Err(e) => {
                tracing::warn!(err = format!("{e:#}"), "Unfollow from tap failed");
                return toast(notifier, callback_id, Some(FAILED)).await;
            }
        },
        _ => {}
    }
    let viewer = Viewer {
        chat_id: chat_id.to_string(),
        is_owner,
    };
    let ctx = ScreenCtx { state };
    match render(&route, &viewer, &ctx).await {
        Ok(screen) => {
            if let Err(e) = notifier.edit_card(chat_id, message_id, &screen).await {
                tracing::warn!(err = format!("{e:#}"), "Failed to edit card on tap");
                return toast(notifier, callback_id, Some(FAILED)).await;
            }
            toast(notifier, callback_id, done_toast.as_deref()).await;
        }
        Err(e) if e.is::<BetMissing>() => {
            toast(notifier, callback_id, Some("This bet no longer exists")).await;
        }
        Err(e) => {
            tracing::warn!(err = format!("{e:#}"), "Failed to render screen");
            toast(notifier, callback_id, Some(FAILED)).await;
        }
    }
}

/// Dispatch a single Telegram command and return the reply string.
pub async fn handle_command(
    cmd: &str,
    chat_id: &str,
    full_text: &str,
    first_name: Option<&str>,
    state: &AppState,
) -> String {
    let portfolio = state.portfolio.as_ref();
    let notifier = state.notifier.as_ref();
    let http = &state.http;
    match cmd {
        "start" => {
            let name = first_name.unwrap_or("there");
            format!(
                "👋 Hi {}! I'm the Polymarket Copy Trading Bot.\n\n\
                 Commands:\n\
                 /stats — copy trading results\n\
                 /copy — open copy-trade positions\n\
                 /traders — followed traders\n\
                 /leaderboard — top traders\n\
                 /follow — follow a trader (owner)\n\
                 /unfollow — unfollow a trader (owner)\n\
                 /subscribers — list subscribers (owner)\n\
                 /help — show commands",
                html::escape(name)
            )
        }
        "stats" => match portfolio.stats_summary_copy().await {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!(err = format!("{e:#}"), "Failed to build copy stats");
                "⚠️ Failed to load stats".to_string()
            }
        },
        "copy" => match portfolio.open_copy_summary().await {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!(err = format!("{e:#}"), "Failed to build copy positions");
                "⚠️ Failed to load copy positions".to_string()
            }
        },
        "traders" => {
            // Pull fresh leaderboard stats (rank / Poly PnL) before rendering.
            refresh_followed_trader_stats(http, portfolio).await;
            match portfolio.traders_summary().await {
                Ok(s) => s,
                Err(e) => {
                    tracing::warn!(err = format!("{e:#}"), "Failed to build traders summary");
                    "⚠️ Failed to load traders".to_string()
                }
            }
        }
        "leaderboard" => {
            let (day_res, month_res, all_res) = tokio::join!(
                fetch_leaderboard(http, "DAY"),
                fetch_leaderboard(http, "MONTH"),
                fetch_leaderboard(http, "ALL"),
            );
            match (day_res, month_res, all_res) {
                (Ok(day), Ok(month), Ok(all)) => format_multi_leaderboard(&[
                    ("Today", day.as_slice()),
                    ("This Month", month.as_slice()),
                    ("All Time", all.as_slice()),
                ]),
                (day_res, month_res, all_res) => {
                    if let Err(e) = day_res.as_ref() {
                        tracing::warn!(err = format!("{e:#}"), "Failed to fetch DAY leaderboard");
                    }
                    if let Err(e) = month_res.as_ref() {
                        tracing::warn!(err = format!("{e:#}"), "Failed to fetch MONTH leaderboard");
                    }
                    if let Err(e) = all_res.as_ref() {
                        tracing::warn!(err = format!("{e:#}"), "Failed to fetch ALL leaderboard");
                    }
                    "⚠️ Could not fetch leaderboard — try again shortly.".to_string()
                }
            }
        }
        "subscribers" => {
            if !notifier.is_owner(chat_id) {
                "🔒 Only the bot owner can view subscribers.".to_string()
            } else {
                match portfolio.list_subscribers(notifier.bot_kind()).await {
                    Ok(subs) => crate::format::format_subscribers(&subs),
                    Err(e) => {
                        tracing::warn!(err = format!("{e:#}"), "Failed to load subscribers");
                        "⚠️ Failed to load subscribers".to_string()
                    }
                }
            }
        }
        "follow" => {
            if !notifier.is_owner(chat_id) {
                "🔒 Only the bot owner can follow traders.".to_string()
            } else {
                let arg = full_text.split_whitespace().nth(1).unwrap_or("");
                if arg.is_empty() {
                    "Usage: <code>/follow &lt;wallet_address&gt;</code>\n\nTip: use /leaderboard to browse top traders — wallet addresses are shown there for easy copy.".to_string()
                } else {
                    match follow_trader(state, arg).await {
                        Ok(msg) => msg,
                        Err(e) => format!("⚠️ Failed to follow: {}", html::escape(&e.to_string())),
                    }
                }
            }
        }
        "unfollow" => {
            if !notifier.is_owner(chat_id) {
                "🔒 Only the bot owner can unfollow traders.".to_string()
            } else {
                let arg = full_text.split_whitespace().nth(1).unwrap_or("");
                if arg.is_empty() {
                    "Usage: <code>/unfollow &lt;wallet_address&gt;</code>".to_string()
                } else {
                    match unfollow_trader(state, arg).await {
                        Ok(msg) => msg,
                        Err(e) => {
                            format!("⚠️ Failed to unfollow: {}", html::escape(&e.to_string()))
                        }
                    }
                }
            }
        }
        "help" => "📖 <b>Commands</b>\n\n\
                 /stats — copy trading results\n\
                 /copy — open copy-trade positions\n\
                 /traders — followed traders\n\
                 /leaderboard — top Polymarket traders\n\
                 /follow — follow a trader (owner)\n\
                 /unfollow — unfollow a trader (owner)\n\
                 /subscribers — list subscribers (owner)\n\
                 /help — this message"
            .to_string(),
        _ => format!("❓ Unknown command: /{}\nTry /help", html::escape(cmd)),
    }
}

/// First 8 characters of a wallet (char-safe: never splits a UTF-8 sequence).
pub(super) fn short_wallet(wallet: &str) -> &str {
    wallet
        .char_indices()
        .nth(8)
        .map_or(wallet, |(i, _)| &wallet[..i])
}

/// Follow `wallet`: init bankroll keys, look up stats/username, persist, and
/// return the HTML confirmation line. Does not check ownership; callers gate.
///
/// # Errors
///
/// Returns an error if the trader cannot be stored.
pub async fn follow_trader(state: &AppState, wallet: &str) -> anyhow::Result<String> {
    let portfolio = state.portfolio.as_ref();
    let http = &state.http;
    let short = short_wallet(wallet);
    let strat_key = format!("copy:{short}");
    if let Err(e) = portfolio
        .ensure_key(
            &format!("bankroll:{strat_key}"),
            COPY_TRADER_STARTING_BANKROLL,
        )
        .await
    {
        tracing::warn!(
            err = format!("{e:#}"),
            "Failed to init copy trader bankroll"
        );
    }
    if let Err(e) = portfolio
        .ensure_key(
            &format!("starting_bankroll:{strat_key}"),
            COPY_TRADER_STARTING_BANKROLL,
        )
        .await
    {
        tracing::warn!(
            err = format!("{e:#}"),
            "Failed to init copy trader starting bankroll"
        );
    }
    let stats = fetch_trader_stats(http, wallet, "ALL").await.ok().flatten();
    let mut username = stats.as_ref().and_then(|s| s.username.clone());
    if username.is_none() {
        username = fetch_trader_username(http, wallet).await;
    }
    let display = username.as_deref().unwrap_or(short);
    let (rank, pnl, volume) = stats
        .as_ref()
        .map(|s| (s.rank, Some(s.pnl), Some(s.volume)))
        .unwrap_or((None, None, None));
    portfolio
        .add_followed_trader(wallet, username.as_deref(), "manual", rank, pnl, volume)
        .await?;
    Ok(format!(
        "✅ Now following <b>{}</b> (<code>{}...</code>)\n💰 Bankroll: €{:.0}",
        html::escape(display),
        html::escape(short),
        COPY_TRADER_STARTING_BANKROLL
    ))
}

/// Unfollow `wallet` and return the HTML confirmation line. Does not check
/// ownership; callers gate.
///
/// # Errors
///
/// Returns an error if the trader cannot be deactivated.
pub async fn unfollow_trader(state: &AppState, wallet: &str) -> anyhow::Result<String> {
    state.portfolio.deactivate_trader(wallet).await?;
    Ok(format!(
        "✅ Unfollowed <code>{}...</code>",
        html::escape(short_wallet(wallet))
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commands_map_to_routes() {
        assert_eq!(command_route("start"), Some(Route::Home));
        assert_eq!(command_route("help"), Some(Route::Home));
        assert_eq!(command_route("stats"), Some(Route::Stats));
        assert_eq!(command_route("copy"), Some(Route::Copies { page: 0 }));
        assert_eq!(command_route("traders"), Some(Route::Traders));
        assert_eq!(
            command_route("leaderboard"),
            Some(Route::Leaderboard(Period::Day))
        );
        assert_eq!(command_route("follow"), None);
        assert_eq!(command_route("unfollow"), None);
        assert_eq!(command_route("subscribers"), None);
    }

    #[test]
    fn gate_refuses_non_owner_on_owner_routes() {
        let forged = Route::parse("v1:fo:0xabc:f").unwrap();
        assert_eq!(gate(&forged, false), Err("🔒 Owner only"));
        assert_eq!(gate(&forged, true), Ok(()));
        let uf = Route::parse("v1:uf:0xabc:f:c").unwrap();
        assert_eq!(gate(&uf, false), Err("🔒 Owner only"));
        assert_eq!(gate(&Route::Admin, false), Err("🔒 Owner only"));
        assert_eq!(gate(&Route::Home, false), Ok(()));
    }

    #[test]
    fn strip_tags_makes_plain_toast() {
        assert_eq!(
            strip_tags(
                "✅ Now following <b>A&amp;B</b> (<code>0x1234...</code>)\n💰 Bankroll: €100"
            ),
            "✅ Now following A&B (0x1234...)\n💰 Bankroll: €100"
        );
        assert_eq!(strip_tags(&"x".repeat(300)).chars().count(), 200);
    }

    #[test]
    fn short_wallet_is_char_safe() {
        assert_eq!(short_wallet("0x1234567890"), "0x123456");
        assert_eq!(short_wallet("0x12"), "0x12");
        assert_eq!(short_wallet(""), "");
        assert_eq!(short_wallet("ééééééééééé"), "éééééééé");
    }
}
