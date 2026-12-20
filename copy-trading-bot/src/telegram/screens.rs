//! Copy-bot screens: pure keyboard/text builders plus DB-backed `render`.

use anyhow::Result;
use std::collections::HashSet;

use polymarket_common::format::{
    OpenBetView, TraderRow, format_dollars, format_past_traders, format_subscribers,
    format_traders, truncate,
};
use polymarket_common::storage::portfolio::{Bet, BetLive, Ledger};
use polymarket_common::telegram::cards;
use polymarket_common::telegram::html;
use polymarket_common::telegram::keyboard::{Button, Keyboard};
use polymarket_common::telegram::notifier::TELEGRAM_MAX_CHARS;
use polymarket_common::telegram::screen::{Screen, Viewer};

use super::commands::{Command, short_wallet};
use super::routes::{Origin, Route, valid_wallet};
use crate::scanner::copy_trader::{LeaderboardDisplay, TraderStats, fetch_trader_stats};
use crate::scanner::leaderboard_cache::Period;
use crate::state::AppState;

pub const PAGE_SIZE: usize = 8;
const DIGEST_STATS_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);
/// Past traders listed on one screen.
const PAST_LIMIT: usize = 20;

/// Everything a screen may need, borrowed from the live loop.
pub struct ScreenCtx<'a> {
    pub state: &'a AppState,
}

/// Returned by `render` when a `Bet` route points at a missing bet.
#[derive(Debug)]
pub struct BetMissing;

impl std::fmt::Display for BetMissing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "bet no longer exists")
    }
}
impl std::error::Error for BetMissing {}

fn home_button() -> Button {
    Button::cb("◀ Home", Route::Home.to_data())
}

fn back_home() -> Keyboard {
    Keyboard::new().row(vec![home_button()])
}

pub fn home_keyboard(viewer: &Viewer) -> Keyboard {
    let mut kb = Keyboard::new()
        .row(vec![
            Button::cb("📊 Stats", Route::Stats.to_data()),
            Button::cb("📂 Open copies", Route::Copies { page: 0 }.to_data()),
        ])
        .row(vec![
            Button::cb("👥 Traders", Route::Traders.to_data()),
            Button::cb("🏆 Leaderboard", Route::Leaderboard(Period::Day).to_data()),
        ]);
    if viewer.is_owner {
        kb = kb.row(vec![Button::cb("🛠 Admin", Route::Admin.to_data())]);
    }
    kb
}

pub fn home_screen(viewer: &Viewer) -> Screen {
    Screen {
        text: format!(
            "👋 <b>Polymarket Copy Trading Bot</b>\n\nPick a section below, or use {}.",
            Command::shortcuts()
        ),
        keyboard: home_keyboard(viewer),
        footer: false,
    }
}

/// Where `◀ Back` on a trader card goes.
pub fn back_route(origin: Origin) -> Route {
    match origin {
        Origin::Lb(p) => Route::Leaderboard(p),
        Origin::Followed => Route::Traders,
        Origin::Past => Route::PastTraders,
        Origin::Digest => Route::Digest,
        Origin::Bet { id, alert } => Route::Bet {
            id,
            expanded: false,
            alert,
        },
    }
}

/// Leaderboard tab row; the current tab is prefixed `• `.
pub fn tab_row(current: Period) -> Vec<Button> {
    [
        (Period::Day, "Day"),
        (Period::Month, "Month"),
        (Period::All, "All"),
    ]
    .into_iter()
    .map(|(p, label)| {
        let text = if p == current {
            format!("• {label}")
        } else {
            label.to_string()
        };
        Button::cb(text, Route::Leaderboard(p).to_data())
    })
    .collect()
}

/// Medal for the top three, the number for the rest.
fn place(rank: usize) -> String {
    match rank {
        1 => "🥇".to_string(),
        2 => "🥈".to_string(),
        3 => "🥉".to_string(),
        n => format!("{n}."),
    }
}

/// One line per trader; those in `followed` are ticked and explained below.
fn ranked_lines(rows: &[LeaderboardDisplay], followed: &HashSet<String>) -> String {
    if rows.is_empty() {
        return "No data right now.".to_string();
    }
    let is_followed = |r: &LeaderboardDisplay| followed.contains(&r.wallet.to_lowercase());
    let lines: Vec<String> = rows
        .iter()
        .map(|r| {
            format!(
                "{} {}{} · {} · vol {}",
                place(r.rank),
                html::b(&truncate(&r.name, 24)),
                if is_followed(r) { " ✓" } else { "" },
                format_dollars(r.pnl),
                format_dollars(r.volume)
            )
        })
        .collect();
    let legend = if rows.iter().any(is_followed) {
        "\n\n✓ = we copy them"
    } else {
        ""
    };
    format!("{}{legend}", lines.join("\n"))
}

pub fn leaderboard_text(
    period: Period,
    rows: &[LeaderboardDisplay],
    followed: &HashSet<String>,
) -> String {
    let title = match period {
        Period::Day => "Today",
        Period::Month => "This month",
        Period::All => "All time",
    };
    format!(
        "🏆 <b>Leaderboard</b> — {title}\n\n{}",
        ranked_lines(rows, followed)
    )
}

/// One trader of the daily digest. `all` is their all-time standing, `ours`
/// our record with them and whether we follow them now.
fn digest_text(
    top: &[LeaderboardDisplay],
    i: usize,
    all: Option<&TraderStats>,
    ours: Option<(&TraderRow, bool)>,
) -> String {
    let r = &top[i];
    let medal = match i {
        0..=2 => place(i + 1),
        _ => "🏅".to_string(),
    };
    let mut lines = vec![
        format!(
            "📈 <b>Top traders this month</b> · {} of {}",
            i + 1,
            top.len()
        ),
        String::new(),
        format!("{medal} {}", html::b(&truncate(&r.name, 32))),
        String::new(),
        format!("💰 <b>{}</b> profit this month", format_dollars(r.pnl)),
    ];
    if let Some(s) = all {
        let rank = s.rank.map(|n| format!(" · rank #{n}")).unwrap_or_default();
        lines.push(format!(
            "🏦 {} profit all time{rank}",
            format_dollars(s.pnl)
        ));
    }
    lines.push(format!("📊 {} traded this month", format_dollars(r.volume)));
    lines.push(String::new());
    match ours {
        Some((o, followed)) => {
            lines.push(format!(
                "🤝 With us {}W/{}L · {} · {} open",
                o.wins,
                o.losses,
                cards::money(o.pnl),
                o.open
            ));
            if followed {
                lines.push("✓ We copy them now".to_string());
            }
        }
        None => lines.push("👀 We have never copied them".to_string()),
    }
    lines.join("\n")
}

/// Follow/Unfollow (owner), ◀ ▶ through `top`, and the full leaderboard.
fn digest_keyboard(top: &[LeaderboardDisplay], i: usize, followed: bool, owner: bool) -> Keyboard {
    let from = Origin::Digest;
    let wallet = top[i].wallet.clone();
    let mut kb = Keyboard::new();
    if owner {
        let btn = if followed {
            let confirm = false;
            let r = Route::Unfollow {
                wallet: wallet.clone(),
                from,
                confirm,
            };
            Button::danger("⛔ Unfollow", r.to_data())
        } else {
            let r = Route::Follow {
                wallet: wallet.clone(),
                from,
            };
            let name = truncate(&top[i].name, 24);
            Button::success(format!("✅ Follow {name}"), r.to_data())
        };
        kb = kb.row(vec![btn]);
    }
    // Arrows name the wallet, so a reshuffled leaderboard can't open the wrong trader.
    let go = |label: &str, to: usize| {
        let r = Route::Trader {
            wallet: top[to].wallet.clone(),
            from,
        };
        Button::cb(label, r.to_data())
    };
    let n = top.len();
    let mut nav = vec![Button::url(
        "🔗 Profile",
        format!("https://polymarket.com/profile/{wallet}"),
    )];
    if n > 1 {
        nav.insert(0, go("◀", (i + n - 1) % n));
        nav.push(go("▶", (i + 1) % n));
    }
    kb.row(nav).row(vec![Button::cb(
        "🏆 Full leaderboard",
        Route::Leaderboard(Period::Month).to_data(),
    )])
}

/// The daily digest open at trader `i` of `top`.
///
/// # Panics
///
/// Panics if `i` is out of range.
pub async fn digest_screen(
    state: &AppState,
    top: &[LeaderboardDisplay],
    i: usize,
    owner: bool,
) -> Result<Screen> {
    let wallet = &top[i].wallet;
    let stats = tokio::time::timeout(
        DIGEST_STATS_TIMEOUT,
        fetch_trader_stats(&state.http, wallet, Period::All.as_api()),
    );
    let (all, known) = tokio::join!(stats, state.portfolio.get_trader_by_wallet(wallet));
    let all = match all {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => {
            tracing::warn!(err = format!("{e:#}"), "Failed to fetch all-time stats");
            None
        }
        Err(_) => {
            tracing::warn!(%wallet, "All-time stats timed out");
            None
        }
    };
    let known = known?;
    let followed = known.as_ref().is_some_and(|t| t.active);
    let rows = match &known {
        Some(t) => {
            let bets = state.portfolio.open_bets().await.unwrap_or_default();
            state
                .portfolio
                .rows_for(std::slice::from_ref(t), &bets)
                .await
        }
        None => Vec::new(),
    };
    Ok(Screen {
        text: digest_text(top, i, all.as_ref(), rows.first().map(|r| (r, followed))),
        keyboard: digest_keyboard(top, i, followed, owner),
        footer: true,
    })
}

/// The traders the digest covers, best month first.
pub async fn digest_top(state: &AppState) -> Result<Vec<LeaderboardDisplay>> {
    let rows = state.leaderboard.get(&state.http, Period::Month).await?;
    Ok(rows.iter().take(state.cfg.digest_top_n).cloned().collect())
}

/// `wallet`'s digest card, or `None` once they are out of the digest.
async fn digest_screen_for(
    state: &AppState,
    viewer: &Viewer,
    wallet: &str,
) -> Result<Option<Screen>> {
    let top = match digest_top(state).await {
        Ok(t) => t,
        Err(e) => {
            tracing::warn!(err = format!("{e:#}"), "Failed to load the digest");
            return Ok(None);
        }
    };
    match top
        .iter()
        .position(|r| r.wallet.eq_ignore_ascii_case(wallet))
    {
        Some(i) => digest_screen(state, &top, i, viewer.is_owner)
            .await
            .map(Some),
        None => Ok(None),
    }
}

/// Two buttons per row.
fn pairs(mut kb: Keyboard, buttons: Vec<Button>) -> Keyboard {
    let mut buttons = buttons.into_iter();
    while let Some(first) = buttons.next() {
        kb = kb.row(std::iter::once(first).chain(buttons.next()).collect());
    }
    kb
}

pub fn leaderboard_keyboard(period: Period, rows: &[LeaderboardDisplay]) -> Keyboard {
    let buttons = rows
        .iter()
        .map(|r| {
            Button::cb(
                format!("{}. {}", r.rank, truncate(&r.name, 18)),
                Route::Trader {
                    wallet: r.wallet.clone(),
                    from: Origin::Lb(period),
                }
                .to_data(),
            )
        })
        .collect();
    pairs(Keyboard::new().row(tab_row(period)), buttons).row(vec![home_button()])
}

/// Trader card keyboard. `followed` = actively followed; `positions` = we hold
/// copies of their bets; `owner` = viewer is the owner.
pub fn trader_keyboard(
    wallet: &str,
    from: Origin,
    followed: bool,
    positions: bool,
    owner: bool,
) -> Keyboard {
    let wallet_s = wallet.to_string();
    let mut kb = Keyboard::new();
    if owner {
        let btn = if followed {
            Button::danger(
                "⛔ Unfollow",
                Route::Unfollow {
                    wallet: wallet_s.clone(),
                    from,
                    confirm: false,
                }
                .to_data(),
            )
        } else {
            Button::success(
                "✅ Follow",
                Route::Follow {
                    wallet: wallet_s.clone(),
                    from,
                }
                .to_data(),
            )
        };
        kb = kb.row(vec![btn]);
    }
    let mut row = Vec::new();
    if followed || positions {
        row.push(Button::cb(
            "📂 Positions",
            Route::Positions {
                wallet: wallet_s.clone(),
                from,
            }
            .to_data(),
        ));
    }
    row.push(Button::url(
        "🔗 Profile",
        format!("https://polymarket.com/profile/{wallet}"),
    ));
    kb.row(row)
        .row(vec![Button::cb("◀ Back", back_route(from).to_data())])
}

/// Two-button confirm screen keyboard.
pub fn confirm_keyboard(confirm_data: &str, cancel_data: &str) -> Keyboard {
    Keyboard::new().row(vec![
        Button::danger("✅ Confirm", confirm_data),
        Button::cb("✖ Cancel", cancel_data),
    ])
}

fn page_count(total: usize) -> usize {
    total.div_ceil(PAGE_SIZE).max(1)
}

const COPIES_TITLE: &str = "📂 <b>Open copies</b>";

/// Text of one Copies page (`page` zero-based, already clamped).
pub fn copies_page_text(views: &[OpenBetView], page: usize) -> String {
    if views.is_empty() {
        return format!("{COPIES_TITLE}\n\nNo open copy-trade positions.");
    }
    cards::bets_page(COPIES_TITLE, views, page, PAGE_SIZE)
}

/// One button per bet, numbered from `first`.
fn bet_buttons(mut kb: Keyboard, bets: &[Bet], first: usize) -> Keyboard {
    for (i, b) in bets.iter().enumerate() {
        kb = kb.row(vec![Button::cb(
            cards::bet_button_label(first + i, b),
            Route::Bet {
                id: b.id,
                expanded: false,
                alert: false,
            }
            .to_data(),
        )]);
    }
    kb
}

/// Pair each bet with its current price.
async fn priced<'a>(state: &AppState, bets: &'a [Bet]) -> Vec<OpenBetView<'a>> {
    let ids: Vec<&str> = bets.iter().map(|b| b.market_id.as_str()).collect();
    let prices = state.quick_pm.yes_prices(&ids).await;
    bets.iter()
        .zip(prices)
        .map(|(bet, current_yes_price)| OpenBetView {
            bet,
            current_yes_price,
        })
        .collect()
}

/// Keyboard for one Copies page. `bets` is the slice shown on this page.
pub fn copies_page_keyboard(bets: &[Bet], total: usize, page: usize) -> Keyboard {
    let mut kb = bet_buttons(Keyboard::new(), bets, page * PAGE_SIZE + 1);
    let mut nav = Vec::new();
    if page > 0 {
        nav.push(Button::cb("◀", Route::Copies { page: page - 1 }.to_data()));
    }
    if page + 1 < page_count(total) {
        nav.push(Button::cb("▶", Route::Copies { page: page + 1 }.to_data()));
    }
    if !nav.is_empty() {
        kb = kb.row(nav);
    }
    kb.row(vec![home_button()])
}

/// `👤 name` button opening the copied trader; `◀ Back` there returns to the
/// bet. `None` for bets that are not copies.
pub fn trader_button(bet: &Bet, alert: bool) -> Option<Button> {
    let c = bet.copy_ref.as_ref().filter(|c| valid_wallet(&c.wallet))?;
    Some(Button::cb(
        format!("👤 {}", truncate(c.name(), 32)),
        Route::Trader {
            wallet: c.wallet.clone(),
            from: Origin::Bet { id: bet.id, alert },
        }
        .to_data(),
    ))
}

/// Bet detail screen: the shared card, the trader button for copy bets, and
/// (outside alert context) a back button to the list.
pub fn bet_screen(bet: &Bet, expanded: bool, alert: bool, live: &BetLive) -> Screen {
    let mut s = cards::bet_card(bet, expanded, alert, live);
    if let Some(b) = trader_button(bet, alert) {
        s.keyboard = s.keyboard.row(vec![b]);
    }
    if !alert {
        s.keyboard = s.keyboard.row(vec![Button::cb(
            "◀ Open copies",
            Route::Copies { page: 0 }.to_data(),
        )]);
    }
    s
}

pub fn admin_keyboard(subscribers: usize) -> Keyboard {
    Keyboard::new()
        .row(vec![Button::cb(
            format!("👥 Subscribers ({subscribers})"),
            Route::Subscribers.to_data(),
        )])
        .row(vec![home_button()])
}

/// One button per trader. A stored wallet that is not an address gets none:
/// Telegram rejects the whole message when callback data is too long.
fn trader_buttons(rows: &[TraderRow], from: Origin) -> Vec<Button> {
    rows.iter()
        .filter(|r| valid_wallet(&r.wallet))
        .map(|r| {
            Button::cb(
                truncate(&r.name, 18),
                Route::Trader {
                    wallet: r.wallet.clone(),
                    from,
                }
                .to_data(),
            )
        })
        .collect()
}

/// Followed traders, then `➕ Follow by wallet` (owner) and the past list.
pub fn traders_keyboard(rows: &[TraderRow], past: usize, owner: bool) -> Keyboard {
    let mut kb = pairs(Keyboard::new(), trader_buttons(rows, Origin::Followed));
    if owner {
        kb = kb.row(vec![Button::cb(
            "➕ Follow by wallet",
            Route::FollowPrompt.to_data(),
        )]);
    }
    if past > 0 {
        kb = kb.row(vec![Button::cb(
            format!("🕓 Previously followed ({past})"),
            Route::PastTraders.to_data(),
        )]);
    }
    kb.row(vec![home_button()])
}

pub fn past_traders_keyboard(rows: &[TraderRow]) -> Keyboard {
    pairs(Keyboard::new(), trader_buttons(rows, Origin::Past))
        .row(vec![Button::cb("◀ Back", Route::Traders.to_data())])
}

/// Wallets we follow, lower-cased. Empty (logged) when they cannot be loaded.
async fn followed_wallets(state: &AppState) -> HashSet<String> {
    match state.portfolio.get_active_traders().await {
        Ok(t) => t
            .into_iter()
            .map(|t| t.proxy_wallet.to_lowercase())
            .collect(),
        Err(e) => {
            tracing::warn!(err = format!("{e:#}"), "Failed to load followed traders");
            HashSet::new()
        }
    }
}

fn period_for(origin: Origin) -> Period {
    match origin {
        Origin::Lb(p @ (Period::Day | Period::All)) => p,
        _ => Period::Month,
    }
}

fn period_label(p: Period) -> &'static str {
    match p {
        Period::Day => "today",
        Period::Month => "this month",
        Period::All => "all time",
    }
}

/// Our open copy bets for `wallet`.
fn bets_for_wallet(open: Vec<Bet>, wallet: &str) -> Vec<Bet> {
    open.into_iter()
        .filter(|b| {
            b.copy_ref
                .as_ref()
                .is_some_and(|c| c.wallet.eq_ignore_ascii_case(wallet))
        })
        .collect()
}

/// First line of the trader card; `html::b` escapes, so pass the raw name.
fn trader_header(name: &str) -> String {
    format!("👤 {}", html::b(name))
}

async fn trader_screen(
    ctx: &ScreenCtx<'_>,
    viewer: &Viewer,
    wallet: &str,
    from: Origin,
) -> Result<Screen> {
    let state = ctx.state;
    let known = state.portfolio.get_trader_by_wallet(wallet).await?;
    let followed = known.as_ref().is_some_and(|t| t.active);
    let period = period_for(from);
    // Stats failure must not fail the card.
    let stats = match fetch_trader_stats(&state.http, wallet, period.as_api()).await {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!(err = format!("{e:#}"), "Failed to fetch trader stats");
            None
        }
    };
    let name = known
        .as_ref()
        .and_then(|t| t.username.clone())
        .or_else(|| stats.as_ref().and_then(|s| s.username.clone()))
        .unwrap_or_else(|| short_wallet(wallet).to_string());
    let mut lines = vec![trader_header(&name)];
    if let Some(s) = &stats {
        let rank = s.rank.map_or("—".to_string(), |r| format!("#{r}"));
        lines.push(format!(
            "🏅 Rank {rank} · PnL {} · Vol {} ({})",
            format_dollars(s.pnl),
            format_dollars(s.volume),
            period_label(period)
        ));
    }
    let mut open = 0;
    if let Some(t) = &known {
        let bets = state.portfolio.open_bets().await.unwrap_or_default();
        let rows = state
            .portfolio
            .rows_for(std::slice::from_ref(t), &bets)
            .await;
        if let Some(r) = rows.first() {
            open = r.open;
            lines.push(if followed {
                format!("📋 Copying since {}", t.added_at.format("%Y-%m-%d"))
            } else {
                "📋 Copied before, not followed now".to_string()
            });
            lines.push(format!(
                "🤝 With us {}W/{}L · {} · bankroll €{:.2} · {} open",
                r.wins,
                r.losses,
                cards::money(r.pnl),
                r.bankroll,
                r.open
            ));
            if !followed && r.open > 0 {
                lines.push("↩️ Open copies still close when they sell.".to_string());
            }
        }
    }
    lines.push(format!("🔑 {}", html::code(wallet)));
    Ok(Screen {
        text: lines.join("\n"),
        keyboard: trader_keyboard(wallet, from, followed, open > 0, viewer.is_owner),
        footer: false,
    })
}

async fn positions_screen(ctx: &ScreenCtx<'_>, wallet: &str, from: Origin) -> Result<Screen> {
    let back = Route::Trader {
        wallet: wallet.to_string(),
        from,
    };
    let back_kb = |kb: Keyboard| kb.row(vec![Button::cb("◀ Back", back.to_data())]);
    let name = ctx
        .state
        .portfolio
        .get_trader_by_wallet(wallet)
        .await?
        .and_then(|t| t.username)
        .unwrap_or_else(|| short_wallet(wallet).to_string());
    let title = format!("📂 {}", html::b(&name));
    let bets = bets_for_wallet(ctx.state.portfolio.open_bets().await?, wallet);
    if bets.is_empty() {
        return Ok(Screen {
            text: format!("{title}\n\nNo open copies."),
            keyboard: back_kb(Keyboard::new()),
            footer: false,
        });
    }
    let cap = PAGE_SIZE * 2;
    let views = priced(ctx.state, &bets).await;
    Ok(Screen {
        text: cards::bets_page(&title, &views, 0, cap),
        keyboard: back_kb(bet_buttons(
            Keyboard::new(),
            &bets[..cap.min(bets.len())],
            1,
        )),
        footer: false,
    })
}

/// What happens to `open` copies once their trader is unfollowed.
fn unfollow_text(name: &str, open: usize) -> String {
    let rest = match open {
        0 => String::new(),
        1 => " Their 1 open copy stays and still closes when they sell.".to_string(),
        n => format!(" Their {n} open copies stay and still close when they sell."),
    };
    format!(
        "Unfollow {}?\n\nNo new bets will be copied.{rest}",
        html::b(name)
    )
}

async fn unfollow_confirm_screen(
    ctx: &ScreenCtx<'_>,
    wallet: &str,
    from: Origin,
) -> Result<Screen> {
    let name = ctx
        .state
        .portfolio
        .get_trader_by_wallet(wallet)
        .await?
        .and_then(|t| t.username)
        .unwrap_or_else(|| short_wallet(wallet).to_string());
    let open = bets_for_wallet(ctx.state.portfolio.open_bets().await?, wallet).len();
    Ok(Screen {
        text: unfollow_text(&name, open),
        keyboard: confirm_keyboard(
            &Route::Unfollow {
                wallet: wallet.to_string(),
                from,
                confirm: true,
            }
            .to_data(),
            &Route::Trader {
                wallet: wallet.to_string(),
                from,
            }
            .to_data(),
        ),
        footer: false,
    })
}

/// Render a route for a viewer.
pub async fn render(route: &Route, viewer: &Viewer, ctx: &ScreenCtx<'_>) -> Result<Screen> {
    let state = ctx.state;
    match route {
        Route::Home => Ok(home_screen(viewer)),
        Route::Stats => Ok(Screen {
            text: state.portfolio.stats_summary_copy(&state.quick_pm).await?,
            keyboard: back_home(),
            footer: false,
        }),
        Route::Copies { page } => {
            let bets: Vec<Bet> = state
                .portfolio
                .open_bets()
                .await?
                .into_iter()
                .filter(|b| b.ledger() == Ledger::Copy)
                .collect();
            let total = bets.len();
            let page = (*page).min(page_count(total) - 1);
            let views = priced(state, &bets).await;
            let start = page * PAGE_SIZE;
            let shown = &bets[start..(start + PAGE_SIZE).min(total)];
            Ok(Screen {
                text: copies_page_text(&views, page),
                keyboard: copies_page_keyboard(shown, total, page),
                footer: false,
            })
        }
        Route::Bet {
            id,
            expanded,
            alert,
        } => match state.portfolio.bet_by_id(*id).await? {
            Some(bet) => {
                let live = state.portfolio.bet_live(&state.quick_pm, &bet, None).await;
                Ok(bet_screen(&bet, *expanded, *alert, &live))
            }
            None => Err(BetMissing.into()),
        },
        Route::Traders => {
            let traders = state.portfolio.get_active_traders().await?;
            let past = state.portfolio.get_past_traders().await?.len();
            let bets = state.portfolio.open_bets().await.unwrap_or_default();
            let rows = state.portfolio.rows_for(&traders, &bets).await;
            Ok(Screen {
                text: format_traders(&rows),
                keyboard: traders_keyboard(&rows, past, viewer.is_owner),
                footer: false,
            })
        }
        Route::PastTraders => {
            let mut traders = state.portfolio.get_past_traders().await?;
            traders.truncate(PAST_LIMIT);
            let bets = state.portfolio.open_bets().await.unwrap_or_default();
            let rows = state.portfolio.rows_for(&traders, &bets).await;
            Ok(Screen {
                text: format_past_traders(&rows),
                keyboard: past_traders_keyboard(&rows),
                footer: false,
            })
        }
        Route::Digest => {
            let top = digest_top(state).await?;
            if top.is_empty() {
                return Ok(home_screen(viewer));
            }
            digest_screen(state, &top, 0, viewer.is_owner).await
        }
        Route::Leaderboard(p) => {
            let rows = state.leaderboard.get(&state.http, *p).await?;
            let followed = followed_wallets(state).await;
            Ok(Screen {
                text: leaderboard_text(*p, &rows, &followed),
                keyboard: leaderboard_keyboard(*p, &rows),
                footer: false,
            })
        }
        // Answered by `handle_tap` with a prompt message.
        Route::FollowPrompt => Ok(home_screen(viewer)),
        // Follow and Unfollow{confirm:true} are applied by `handle_tap` first.
        Route::Trader { wallet, from }
        | Route::Follow { wallet, from }
        | Route::Unfollow {
            wallet,
            from,
            confirm: true,
        } => {
            if *from == Origin::Digest
                && let Some(s) = digest_screen_for(state, viewer, wallet).await?
            {
                return Ok(s);
            }
            trader_screen(ctx, viewer, wallet, *from).await
        }
        Route::Positions { wallet, from } => positions_screen(ctx, wallet, *from).await,
        Route::Unfollow {
            wallet,
            from,
            confirm: false,
        } => unfollow_confirm_screen(ctx, wallet, *from).await,
        Route::Admin => {
            let subs = state
                .portfolio
                .list_subscribers(state.notifier.bot_kind())
                .await?;
            let active = subs.iter().filter(|r| r.active).count();
            Ok(Screen {
                text: html::b("🛠 Admin"),
                keyboard: admin_keyboard(active),
                footer: false,
            })
        }
        Route::Subscribers => {
            let rows = state
                .portfolio
                .list_subscribers(state.notifier.bot_kind())
                .await?;
            Ok(Screen {
                text: format_subscribers(&rows, TELEGRAM_MAX_CHARS),
                keyboard: Keyboard::new().row(vec![Button::cb("◀ Admin", Route::Admin.to_data())]),
                footer: false,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use polymarket_common::storage::portfolio::BetSide;

    const W: &str = "0x1234567890abcdef1234567890abcdef12345678";

    fn datas(kb: &Keyboard) -> Vec<String> {
        kb.rows
            .iter()
            .flatten()
            .filter_map(|b| match b {
                Button::Callback { data, .. } => Some(data.clone()),
                _ => None,
            })
            .collect()
    }
    fn texts(kb: &Keyboard) -> Vec<String> {
        kb.rows
            .iter()
            .flatten()
            .map(|b| match b {
                Button::Callback { text, .. } | Button::Url { text, .. } => text.clone(),
            })
            .collect()
    }
    fn viewer(is_owner: bool) -> Viewer {
        Viewer {
            chat_id: "1".into(),
            is_owner,
        }
    }

    fn sample_bet() -> Bet {
        Bet {
            id: 5,
            market_id: "m".into(),
            question: "q".into(),
            side: BetSide::Yes,
            entry_price: 0.4,
            slipped_price: 0.41,
            shares: 10.0,
            cost: 4.1,
            fee_paid: 0.0,
            estimated_prob: 0.5,
            confidence: 0.5,
            edge: 0.1,
            kelly_size: 0.05,
            reasoning: String::new(),
            end_date: None,
            context: None,
            strategy: "balanced".into(),
            source: "xgboost".into(),
            url: "https://polymarket.com/e/x".into(),
            event_slug: None,
            placed_at: chrono::Utc::now(),
            resolved: false,
            won: None,
            pnl: None,
            resolved_at: None,
            copy_ref: None,
        }
    }

    fn copy_bet() -> Bet {
        let mut b = sample_bet();
        b.copy_ref = Some(polymarket_common::storage::portfolio::CopyRef {
            trader: "alice".into(),
            wallet: W.into(),
            price: 0.4,
            size_usd: 10.0,
            rank: None,
            pnl: None,
        });
        b
    }

    #[test]
    fn bet_screen_back_row_only_outside_alerts_and_trader_always() {
        let b = copy_bet();
        let trader = format!("v1:tr:{W}:b5");
        let list = bet_screen(&b, true, false, &BetLive::default());
        assert!(datas(&list.keyboard).contains(&"v1:cp:0".to_string()));
        assert!(datas(&list.keyboard).contains(&trader));
        let alert = bet_screen(&b, true, true, &BetLive::default());
        assert!(!datas(&alert.keyboard).contains(&"v1:cp:0".to_string()));
        assert!(datas(&alert.keyboard).contains(&format!("v1:tr:{W}:a5")));
        assert!(datas(&alert.keyboard).contains(&"v1:bet:5:a".to_string()));
        assert!(texts(&alert.keyboard).contains(&"👤 alice".to_string()));
    }

    #[test]
    fn home_admin_only_for_owner() {
        assert!(!datas(&home_keyboard(&viewer(false))).contains(&"v1:admin".to_string()));
        assert!(datas(&home_keyboard(&viewer(true))).contains(&"v1:admin".to_string()));
    }

    #[test]
    fn non_owner_unfollowed_has_no_follow_button() {
        let kb = trader_keyboard(W, Origin::Followed, false, false, false);
        assert!(!datas(&kb).iter().any(|d| d.starts_with("v1:fo:")));
        assert!(!datas(&kb).iter().any(|d| d.starts_with("v1:pos:")));
        assert!(texts(&kb).contains(&"🔗 Profile".to_string()));
    }

    #[test]
    fn owner_followed_has_unfollow_and_positions() {
        let kb = trader_keyboard(W, Origin::Lb(Period::Day), true, false, true);
        let d = datas(&kb);
        assert!(d.contains(&format!("v1:uf:{W}:ld")));
        assert!(d.contains(&format!("v1:pos:{W}:ld")));
        assert!(!d.iter().any(|x| x.starts_with("v1:fo:")));
        assert!(d.contains(&"v1:lb:d".to_string()));
    }

    #[test]
    fn owner_unfollowed_has_follow_only() {
        let kb = trader_keyboard(W, Origin::Digest, false, false, true);
        let d = datas(&kb);
        assert!(d.contains(&format!("v1:fo:{W}:g")));
        assert!(!d.iter().any(|x| x.starts_with("v1:uf:")));
        assert!(d.contains(&"v1:dg".to_string()));
    }

    #[test]
    fn unfollowed_trader_with_open_copies_keeps_positions() {
        let kb = trader_keyboard(W, Origin::Past, false, true, true);
        assert!(datas(&kb).contains(&format!("v1:pos:{W}:p")));
        assert!(datas(&kb).contains(&format!("v1:fo:{W}:p")));
    }

    #[test]
    fn unfollow_text_says_what_happens_to_open_copies() {
        assert!(!unfollow_text("a", 0).contains("Their"));
        assert!(unfollow_text("a<b", 1).contains("a&lt;b"));
        assert!(unfollow_text("a", 1).contains("1 open copy stays and still closes"));
        assert!(unfollow_text("a", 2).contains("2 open copies stay and still close"));
    }

    #[test]
    fn a_stored_wallet_that_is_not_an_address_gets_no_button() {
        let row = |wallet: &str| TraderRow {
            name: "bob".into(),
            wallet: wallet.into(),
            wallet_short: String::new(),
            rank: None,
            poly_pnl: None,
            poly_pnl_month: None,
            bankroll: 0.0,
            starting_bankroll: 0.0,
            wins: 0,
            losses: 0,
            pnl: 0.0,
            open: 0,
        };
        let good = "0x1234567890abcdef1234567890abcdef12345678";
        let rows = [
            row(&format!("https://polymarket.com/profile/{good}")),
            row(good),
        ];
        assert_eq!(trader_buttons(&rows, Origin::Followed).len(), 1);
    }

    #[test]
    fn traders_keyboard_adds_follow_for_owner_and_past_when_any() {
        let owner = datas(&traders_keyboard(&[], 2, true));
        assert_eq!(owner, vec!["v1:ask", "v1:past", "v1:home"]);
        assert_eq!(datas(&traders_keyboard(&[], 0, false)), vec!["v1:home"]);
    }

    #[test]
    fn trader_header_escapes_once() {
        assert_eq!(trader_header("A&B"), "👤 <b>A&amp;B</b>");
    }

    #[test]
    fn back_routes() {
        assert_eq!(
            back_route(Origin::Lb(Period::Day)),
            Route::Leaderboard(Period::Day)
        );
        assert_eq!(back_route(Origin::Followed), Route::Traders);
        assert_eq!(back_route(Origin::Digest), Route::Digest);
        assert_eq!(back_route(Origin::Past), Route::PastTraders);
        assert_eq!(
            back_route(Origin::Bet { id: 5, alert: true }).to_data(),
            "v1:bet:5:a"
        );
    }

    #[test]
    fn tab_row_marks_current() {
        for (p, expect) in [
            (Period::Day, ["• Day", "Month", "All"]),
            (Period::Month, ["Day", "• Month", "All"]),
            (Period::All, ["Day", "Month", "• All"]),
        ] {
            let kb = Keyboard::new().row(tab_row(p));
            assert_eq!(texts(&kb), expect);
        }
    }

    #[test]
    fn leaderboard_buttons_link_to_trader_with_origin() {
        let rows = vec![LeaderboardDisplay {
            rank: 1,
            name: "a<b>".into(),
            pnl: 1500.0,
            volume: 2.0,
            wallet: W.into(),
        }];
        let kb = leaderboard_keyboard(Period::Month, &rows);
        assert!(texts(&kb).contains(&"1. a<b>".to_string()));
        assert!(datas(&kb).contains(&format!("v1:tr:{W}:lm")));
        let t = leaderboard_text(Period::Month, &rows, &[W.to_string()].into());
        assert!(t.contains("🥇 <b>a&lt;b&gt;</b> ✓ · $2K · vol $2"), "{t}");
        assert!(t.contains("✓ = we copy them"));
        assert!(!leaderboard_text(Period::Month, &rows, &HashSet::new()).contains('✓'));
    }

    fn digest_rows(n: usize) -> Vec<LeaderboardDisplay> {
        (1..=n)
            .map(|rank| LeaderboardDisplay {
                rank,
                name: format!("t<{rank}"),
                pnl: 1500.0,
                volume: 2_000_000.0,
                wallet: format!("0x{rank:040}"),
            })
            .collect()
    }

    fn trader_row() -> TraderRow {
        TraderRow {
            name: "a".into(),
            wallet: W.into(),
            wallet_short: "0x123456".into(),
            rank: None,
            poly_pnl: None,
            poly_pnl_month: None,
            bankroll: 1000.0,
            starting_bankroll: 1000.0,
            wins: 9,
            losses: 8,
            pnl: -6.85,
            open: 2,
        }
    }

    #[test]
    fn digest_text_describes_one_trader() {
        let top = digest_rows(5);
        let all = TraderStats {
            rank: Some(27),
            pnl: 512_000.0,
            volume: 1.0,
            username: None,
        };
        let t = digest_text(&top, 1, Some(&all), None);
        for want in [
            "· 2 of 5\n\n🥈 <b>t&lt;2</b>\n",
            "💰 <b>$2K</b> profit this month\n🏦 $512K profit all time · rank #27\n📊 $2.0M traded",
            "👀 We have never copied them",
        ] {
            assert!(t.contains(want), "missing {want:?} in\n{t}");
        }
        assert!(!t.contains("t&lt;1"));

        let row = trader_row();
        let t = digest_text(&top, 4, None, Some((&row, true)));
        assert!(t.contains("🏅 <b>t&lt;5</b>"), "{t}");
        assert!(!t.contains("all time"), "{t}");
        assert!(
            t.ends_with("🤝 With us 9W/8L · −€6.85 · 2 open\n✓ We copy them now"),
            "{t}"
        );
        assert!(!digest_text(&top, 4, None, Some((&row, false))).contains('✓'));
    }

    #[test]
    fn digest_arrows_wrap_around() {
        let top = digest_rows(3);
        let kb = digest_keyboard(&top, 0, false, false);
        let d = datas(&kb);
        assert_eq!(d[0], format!("v1:tr:{}:g", top[2].wallet));
        assert_eq!(d[1], format!("v1:tr:{}:g", top[1].wallet));
        let last = datas(&digest_keyboard(&top, 2, false, false));
        assert_eq!(last[1], format!("v1:tr:{}:g", top[0].wallet));
        let only = texts(&digest_keyboard(&top[..1], 0, false, false));
        assert_eq!(only, ["🔗 Profile", "🏆 Full leaderboard"]);
    }

    #[test]
    fn digest_follow_button_is_owner_only_and_matches_state() {
        let top = digest_rows(2);
        let first = |followed, owner| texts(&digest_keyboard(&top, 0, followed, owner))[0].clone();
        assert_eq!(first(false, true), "✅ Follow t<1");
        assert_eq!(first(true, true), "⛔ Unfollow");
        assert_eq!(first(false, false), "◀");
    }

    #[test]
    fn copies_nav_and_empty_text() {
        let kb = copies_page_keyboard(&[], 17, 0);
        assert!(datas(&kb).contains(&"v1:cp:1".to_string()));
        assert!(!texts(&kb).contains(&"◀".to_string()));
        assert!(copies_page_text(&[], 0).contains("No open copy-trade positions"));
    }

    #[test]
    fn confirm_keyboard_has_exactly_two() {
        let kb = confirm_keyboard("v1:uf:x:f:c", "v1:tr:x:f");
        assert_eq!(datas(&kb), vec!["v1:uf:x:f:c", "v1:tr:x:f"]);
    }

    #[test]
    fn period_for_origin() {
        assert_eq!(period_for(Origin::Lb(Period::Day)), Period::Day);
        assert_eq!(period_for(Origin::Lb(Period::All)), Period::All);
        assert_eq!(period_for(Origin::Lb(Period::Month)), Period::Month);
        assert_eq!(period_for(Origin::Followed), Period::Month);
        assert_eq!(period_for(Origin::Digest), Period::Month);
    }
}
