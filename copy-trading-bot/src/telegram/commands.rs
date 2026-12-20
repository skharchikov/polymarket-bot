//! Telegram command dispatch for the copy-trading bot.

use super::routes::{Origin, Route, find_wallet};
use super::screens::{BetMissing, ScreenCtx, render};
use crate::cycles::copy_trade::COPY_TRADER_STARTING_BANKROLL;
use crate::scanner::copy_trader::{fetch_trader_stats, fetch_trader_username};
use crate::scanner::leaderboard_cache::Period;
use crate::state::AppState;
use polymarket_common::runtime;
use polymarket_common::telegram::command;
use polymarket_common::telegram::html;
use polymarket_common::telegram::screen::Viewer;
use polymarket_common::telegram::update::Update;
use strum::{EnumIter, EnumMessage, EnumString, IntoEnumIterator, IntoStaticStr};

/// Every command the bot answers, in menu order; the message is its menu description.
#[derive(Debug, Clone, Copy, PartialEq, Eq, EnumIter, EnumMessage, EnumString, IntoStaticStr)]
#[strum(serialize_all = "lowercase")]
pub enum Command {
    #[strum(message = "Main menu")]
    Start,
    #[strum(message = "Portfolio statistics")]
    Stats,
    #[strum(message = "Copied positions")]
    Copy,
    #[strum(message = "Followed traders")]
    Traders,
    #[strum(message = "Top traders")]
    Leaderboard,
    #[strum(message = "Help")]
    Help,
    #[strum(message = "Follow a trader (owner)")]
    Follow,
    #[strum(message = "Unfollow a trader (owner)")]
    Unfollow,
    #[strum(message = "List subscribers (owner)")]
    Subscribers,
}

/// How a command is answered: with a screen, or with text for the owner.
#[derive(Debug, PartialEq, Eq)]
enum Action {
    Open(Route),
    Follow,
    Unfollow,
    Subscribers,
}

impl Command {
    fn action(self) -> Action {
        match self {
            Self::Start | Self::Help => Action::Open(Route::Home),
            Self::Stats => Action::Open(Route::Stats),
            Self::Copy => Action::Open(Route::Copies { page: 0 }),
            Self::Traders => Action::Open(Route::Traders),
            Self::Leaderboard => Action::Open(Route::Leaderboard(Period::Day)),
            Self::Follow => Action::Follow,
            Self::Unfollow => Action::Unfollow,
            Self::Subscribers => Action::Subscribers,
        }
    }

    fn is_owner_only(self) -> bool {
        !matches!(self.action(), Action::Open(_))
    }

    /// Entries for Telegram's `/` menu that everyone sees.
    pub fn menu() -> Vec<(&'static str, &'static str)> {
        command::menu(Self::iter().filter(|c| !c.is_owner_only()))
    }

    /// Extra `/` menu entries for the owner's chat.
    pub fn owner_menu() -> Vec<(&'static str, &'static str)> {
        command::menu(Self::iter().filter(|c| c.is_owner_only()))
    }

    /// `"/stats, /copy, …"`: the public commands that lead away from the home screen.
    pub fn shortcuts() -> String {
        command::slash_list(
            Self::iter().filter(|c| !c.is_owner_only() && c.action() != Action::Open(Route::Home)),
        )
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

/// Slow owner actions answer the tap immediately with this toast.
pub fn answer_first_toast(route: &Route) -> Option<&'static str> {
    match route {
        Route::Follow { .. } => Some("⏳ Following…"),
        Route::Unfollow { confirm: true, .. } => Some("⏳ Unfollowing…"),
        _ => None,
    }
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

/// Answer one Telegram update.
pub async fn handle_update(state: &AppState, update: Update) {
    match update {
        Update::Command {
            chat_id, cmd, text, ..
        } => {
            let reply = match cmd.parse::<Command>().map(Command::action) {
                Ok(Action::Open(route)) => {
                    let viewer = Viewer {
                        is_owner: state.notifier.is_owner(&chat_id),
                        chat_id: chat_id.clone(),
                    };
                    let screen = render(&route, &viewer, &ScreenCtx { state }).await;
                    return runtime::reply_screen(&state.notifier, &chat_id, screen).await;
                }
                Ok(Action::Follow) => follow_reply(state, &chat_id, &text).await,
                Ok(Action::Unfollow) => unfollow_reply(state, &chat_id, &text).await,
                Ok(Action::Subscribers) => subscribers_reply(state, &chat_id).await,
                Err(_) => format!("❓ Unknown command: /{}\nTry /help", html::escape(&cmd)),
            };
            runtime::reply_text(&state.notifier, &chat_id, &reply).await;
        }
        Update::Text {
            chat_id,
            from_id,
            text,
            is_reply,
        } => handle_text(state, &chat_id, &from_id, &text, is_reply).await,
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
    if route == Route::FollowPrompt {
        toast(notifier, callback_id, None).await;
        if let Err(e) = notifier
            .send_prompt(
                chat_id,
                "Send me the trader's wallet address or Polymarket profile link.",
                "0x…",
            )
            .await
        {
            tracing::warn!(err = %e, "Failed to send the wallet prompt");
        }
        return;
    }
    // Follow / unfollow hit the network and the DB, so answer the tap first
    // (a late answer shows a spinner then "query is too old"); the outcome is
    // reported as a line on the re-rendered card.
    let toast_first = answer_first_toast(&route);
    if let Some(t) = toast_first {
        toast(notifier, callback_id, Some(t)).await;
    }
    // Owner-only state changes happen here, then the trader card is rendered.
    // `note` is an HTML line appended to the card (slow routes only).
    let mut note: Option<String> = None;
    match &route {
        Route::Follow { wallet, .. } => match state.portfolio.get_trader_by_wallet(wallet).await {
            Ok(Some(t)) if t.active => {
                let name = t
                    .username
                    .unwrap_or_else(|| short_wallet(wallet).to_string());
                note = Some(format!("Already following {}", html::escape(&name)));
            }
            Ok(past) => match follow_trader(
                state,
                past.as_ref().map_or(wallet.as_str(), |t| &t.proxy_wallet),
            )
            .await
            {
                Ok(msg) => note = Some(msg),
                Err(e) => {
                    tracing::warn!(err = format!("{e:#}"), "Follow from tap failed");
                    note = Some(format!("{FAILED} — follow failed, try again"));
                }
            },
            Err(e) => {
                tracing::warn!(err = format!("{e:#}"), "Follow lookup failed");
                note = Some(format!("{FAILED} — follow failed, try again"));
            }
        },
        Route::Unfollow {
            wallet,
            confirm: true,
            ..
        } => match unfollow_trader(state, wallet).await {
            Ok(msg) => note = Some(msg),
            Err(e) => {
                tracing::warn!(err = format!("{e:#}"), "Unfollow from tap failed");
                note = Some(format!("{FAILED} — unfollow failed, try again"));
            }
        },
        _ => {}
    }
    let viewer = Viewer {
        chat_id: chat_id.to_string(),
        is_owner,
    };
    let ctx = ScreenCtx { state };
    let answered = toast_first.is_some();
    match render(&route, &viewer, &ctx).await {
        Ok(mut screen) => {
            if let Some(n) = &note {
                screen.text = format!("{}\n\n{n}", screen.text);
            }
            if let Err(e) = notifier.edit_card(chat_id, message_id, &screen).await {
                tracing::warn!(err = format!("{e:#}"), "Failed to edit card on tap");
                if !answered {
                    toast(notifier, callback_id, Some(FAILED)).await;
                }
                return;
            }
            if !answered {
                toast(notifier, callback_id, None).await;
            }
        }
        Err(e) if !answered && e.is::<BetMissing>() => {
            toast(notifier, callback_id, Some("This bet no longer exists")).await;
        }
        Err(e) => {
            tracing::warn!(err = format!("{e:#}"), "Failed to render screen");
            if !answered {
                toast(notifier, callback_id, Some(FAILED)).await;
            }
        }
    }
}

/// Handle a plain text message: a wallet address from the owner opens that
/// trader's card. Anyone else's text is ignored.
pub async fn handle_text(
    state: &AppState,
    chat_id: &str,
    from_id: &str,
    text: &str,
    is_reply: bool,
) {
    let notifier = state.notifier.as_ref();
    if !notifier.is_owner_tap(chat_id, from_id) {
        return;
    }
    let Some(wallet) = known_wallet(state, text).await else {
        if is_reply {
            let msg = "I couldn't find a wallet address in that. It starts with <code>0x</code> and has 40 more characters.";
            runtime::reply_text(notifier, chat_id, msg).await;
        }
        return;
    };
    let viewer = Viewer {
        chat_id: chat_id.to_string(),
        is_owner: true,
    };
    let route = Route::Trader {
        wallet,
        from: Origin::Followed,
    };
    let screen = render(&route, &viewer, &ScreenCtx { state }).await;
    runtime::reply_screen(notifier, chat_id, screen).await;
}

/// The wallet in `text`, spelled the way it is stored when we know the trader.
async fn known_wallet(state: &AppState, text: &str) -> Option<String> {
    let wallet = find_wallet(text)?;
    match state.portfolio.get_trader_by_wallet(&wallet).await {
        Ok(Some(t)) => Some(t.proxy_wallet),
        Ok(None) => Some(wallet),
        Err(e) => {
            tracing::warn!(err = format!("{e:#}"), "Wallet lookup failed");
            Some(wallet)
        }
    }
}

/// The trader named in `text`: a followed one stored exactly as typed, so a
/// wallet that is not an address can still be removed, else the address in it.
async fn wallet_to_unfollow(state: &AppState, text: &str) -> Option<String> {
    if let Some(arg) = text.split_whitespace().nth(1)
        && let Ok(Some(t)) = state.portfolio.get_trader_by_wallet(arg).await
        && t.active
    {
        return Some(t.proxy_wallet);
    }
    known_wallet(state, text).await
}

async fn subscribers_reply(state: &AppState, chat_id: &str) -> String {
    let notifier = state.notifier.as_ref();
    if !notifier.is_owner(chat_id) {
        return "🔒 Only the bot owner can view subscribers.".to_string();
    }
    match state.portfolio.list_subscribers(notifier.bot_kind()).await {
        Ok(subs) => polymarket_common::format::format_subscribers(&subs, usize::MAX),
        Err(e) => {
            tracing::warn!(err = format!("{e:#}"), "Failed to load subscribers");
            "⚠️ Failed to load subscribers".to_string()
        }
    }
}

async fn follow_reply(state: &AppState, chat_id: &str, text: &str) -> String {
    if !state.notifier.is_owner(chat_id) {
        return "🔒 Only the bot owner can follow traders.".to_string();
    }
    let Some(wallet) = known_wallet(state, text).await else {
        return "Usage: <code>/follow &lt;wallet_address&gt;</code>\n\nTip: browse /leaderboard and tap a trader to follow.".to_string();
    };
    match follow_trader(state, &wallet).await {
        Ok(msg) => msg,
        Err(e) => format!("⚠️ Failed to follow: {}", html::escape(&e.to_string())),
    }
}

async fn unfollow_reply(state: &AppState, chat_id: &str, text: &str) -> String {
    if !state.notifier.is_owner(chat_id) {
        return "🔒 Only the bot owner can unfollow traders.".to_string();
    }
    let Some(wallet) = wallet_to_unfollow(state, text).await else {
        return "Usage: <code>/unfollow &lt;wallet_address&gt;</code>".to_string();
    };
    match unfollow_trader(state, &wallet).await {
        Ok(msg) => msg,
        Err(e) => format!("⚠️ Failed to unfollow: {}", html::escape(&e.to_string())),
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
    let bankroll = match portfolio.strategy_bankroll(&strat_key).await {
        Ok(b) => format!("\n💰 Bankroll: €{b:.2}"),
        Err(e) => {
            tracing::warn!(err = format!("{e:#}"), "Failed to load trader bankroll");
            String::new()
        }
    };
    Ok(format!(
        "✅ Now following <b>{}</b> (<code>{}...</code>){bankroll}",
        html::escape(display),
        html::escape(short),
    ))
}

/// Unfollow `wallet` and return the HTML confirmation line. Does not check
/// ownership; callers gate.
///
/// # Errors
///
/// Returns an error if the trader cannot be deactivated.
pub async fn unfollow_trader(state: &AppState, wallet: &str) -> anyhow::Result<String> {
    if !state.portfolio.deactivate_trader(wallet).await? {
        return Ok("Not following this trader".to_string());
    }
    Ok(format!(
        "✅ Unfollowed <code>{}...</code>",
        html::escape(short_wallet(wallet))
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slow_routes_answer_first() {
        let w = "0x1234567890abcdef1234567890abcdef12345678".to_string();
        let from = super::super::routes::Origin::Followed;
        assert_eq!(
            answer_first_toast(&Route::Follow {
                wallet: w.clone(),
                from
            }),
            Some("⏳ Following…")
        );
        assert_eq!(
            answer_first_toast(&Route::Unfollow {
                wallet: w.clone(),
                from,
                confirm: true
            }),
            Some("⏳ Unfollowing…")
        );
        assert_eq!(
            answer_first_toast(&Route::Unfollow {
                wallet: w,
                from,
                confirm: false
            }),
            None
        );
        assert_eq!(answer_first_toast(&Route::Home), None);
    }

    #[test]
    fn commands_map_to_actions() {
        let action = |cmd: &str| cmd.parse::<Command>().ok().map(Command::action);
        let open = |route| Some(Action::Open(route));
        assert_eq!(action("start"), open(Route::Home));
        assert_eq!(action("help"), open(Route::Home));
        assert_eq!(action("stats"), open(Route::Stats));
        assert_eq!(action("copy"), open(Route::Copies { page: 0 }));
        assert_eq!(action("traders"), open(Route::Traders));
        assert_eq!(action("leaderboard"), open(Route::Leaderboard(Period::Day)));
        assert_eq!(action("follow"), Some(Action::Follow));
        assert_eq!(action("unfollow"), Some(Action::Unfollow));
        assert_eq!(action("subscribers"), Some(Action::Subscribers));
        assert_eq!(action("nope"), None);
    }

    #[test]
    fn menus_split_public_and_owner_commands() {
        assert_eq!(
            Command::menu(),
            [
                ("start", "Main menu"),
                ("stats", "Portfolio statistics"),
                ("copy", "Copied positions"),
                ("traders", "Followed traders"),
                ("leaderboard", "Top traders"),
                ("help", "Help"),
            ]
        );
        assert_eq!(
            Command::owner_menu(),
            [
                ("follow", "Follow a trader (owner)"),
                ("unfollow", "Unfollow a trader (owner)"),
                ("subscribers", "List subscribers (owner)"),
            ]
        );
    }

    #[test]
    fn shortcuts_skip_home_and_owner_commands() {
        assert_eq!(
            Command::shortcuts(),
            "/stats, /copy, /traders, /leaderboard"
        );
    }

    #[test]
    fn gate_refuses_non_owner_on_owner_routes() {
        let forged = Route::parse("v1:fo:0x1234567890abcdef1234567890abcdef12345678:f").unwrap();
        assert_eq!(gate(&forged, false), Err("🔒 Owner only"));
        assert_eq!(gate(&forged, true), Ok(()));
        let uf = Route::parse("v1:uf:0x1234567890abcdef1234567890abcdef12345678:f:c").unwrap();
        assert_eq!(gate(&uf, false), Err("🔒 Owner only"));
        assert_eq!(gate(&Route::Admin, false), Err("🔒 Owner only"));
        assert_eq!(gate(&Route::Home, false), Ok(()));
    }

    #[test]
    fn short_wallet_is_char_safe() {
        assert_eq!(short_wallet("0x1234567890"), "0x123456");
        assert_eq!(short_wallet("0x12"), "0x12");
        assert_eq!(short_wallet(""), "");
        assert_eq!(short_wallet("ééééééééééé"), "éééééééé");
    }
}
