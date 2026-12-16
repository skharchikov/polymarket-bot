//! Copy-bot screens: pure keyboard/text builders plus DB-backed `render`.

use anyhow::Result;
use polymarket_common::format::{TraderRow, format_dollars, format_subscribers, truncate};
use polymarket_common::storage::portfolio::{Bet, BetSide};
use polymarket_common::telegram::cards;
use polymarket_common::telegram::html;
use polymarket_common::telegram::keyboard::{Button, Keyboard};
use polymarket_common::telegram::screen::{Screen, Viewer};

use super::commands::short_wallet;
use super::routes::{Origin, Route};
use crate::scanner::copy_trader::{LeaderboardDisplay, fetch_trader_stats};
use crate::scanner::leaderboard_cache::Period;
use crate::state::AppState;

pub const PAGE_SIZE: usize = 8;
const LEADERBOARD_TOP: usize = 10;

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
        text: "👋 <b>Polymarket Copy Trading Bot</b>\n\nPick a section below, or use /stats, /copy, /traders, /leaderboard."
            .to_string(),
        keyboard: home_keyboard(viewer),
    }
}

/// Where `◀ Back` on a trader card goes.
pub fn back_route(origin: Origin) -> Route {
    match origin {
        Origin::Lb(p) => Route::Leaderboard(p),
        Origin::Followed => Route::Traders,
        Origin::Digest => Route::Home,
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

pub fn leaderboard_keyboard(period: Period, rows: &[LeaderboardDisplay]) -> Keyboard {
    let mut kb = Keyboard::new().row(tab_row(period));
    for r in rows.iter().take(LEADERBOARD_TOP) {
        kb = kb.row(vec![Button::cb(
            format!(
                "#{} {} · {}",
                r.rank,
                truncate(&r.name, 24),
                format_dollars(r.pnl)
            ),
            Route::Trader {
                wallet: r.wallet.clone(),
                from: Origin::Lb(period),
            }
            .to_data(),
        )]);
    }
    kb.row(vec![home_button()])
}

/// Trader card keyboard. `followed` = actively followed; `owner` = viewer is the owner.
pub fn trader_keyboard(wallet: &str, from: Origin, followed: bool, owner: bool) -> Keyboard {
    let wallet_s = wallet.to_string();
    let mut kb = Keyboard::new();
    if owner {
        let btn = if followed {
            Button::cb(
                "⛔ Unfollow",
                Route::Unfollow {
                    wallet: wallet_s.clone(),
                    from,
                    confirm: false,
                }
                .to_data(),
            )
        } else {
            Button::cb(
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
    if followed {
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
        Button::cb("✅ Confirm", confirm_data),
        Button::cb("✖ Cancel", cancel_data),
    ])
}

fn page_count(total: usize) -> usize {
    total.div_ceil(PAGE_SIZE).max(1)
}

/// Header text for the Copies screen (`page` zero-based, already clamped).
pub fn copies_page_text(total: usize, page: usize) -> String {
    if total == 0 {
        return "📂 <b>Open copies</b>\n\nNo open copy-trade positions.".to_string();
    }
    format!(
        "📂 <b>Open copies</b> {}/{}\n\n{} open — tap one for details.",
        page + 1,
        page_count(total),
        total
    )
}

fn bet_buttons(mut kb: Keyboard, bets: &[Bet]) -> Keyboard {
    for b in bets {
        let dot = match b.side {
            BetSide::Yes => "🟢",
            BetSide::No => "🔴",
        };
        kb = kb.row(vec![Button::cb(
            format!("{dot} {}", truncate(&b.question, 40)),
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

/// Keyboard for one Copies page. `bets` is the slice shown on this page.
pub fn copies_page_keyboard(bets: &[Bet], total: usize, page: usize) -> Keyboard {
    let mut kb = bet_buttons(Keyboard::new(), bets);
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

/// Bet detail screen: the shared card, the live price line when known, the
/// `👤 Trader` button for copy bets, and (outside alert context) a back
/// button to the list.
pub fn bet_screen(bet: &Bet, expanded: bool, alert: bool, yes_price: Option<f64>) -> Screen {
    let mut s = cards::bet_card(bet, expanded, alert);
    if let Some(p) = yes_price {
        cards::add_live_line(&mut s, bet, p);
    }
    if let Some(c) = &bet.copy_ref {
        s.keyboard = s.keyboard.row(vec![Button::cb(
            format!("👤 {}", c.trader),
            Route::Trader {
                wallet: c.wallet.clone(),
                from: Origin::Followed,
            }
            .to_data(),
        )]);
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

/// One button per followed trader.
pub fn traders_keyboard(rows: &[TraderRow]) -> Keyboard {
    let mut kb = Keyboard::new();
    for r in rows {
        kb = kb.row(vec![Button::cb(
            truncate(&r.name, 32),
            Route::Trader {
                wallet: r.wallet.clone(),
                from: Origin::Followed,
            }
            .to_data(),
        )]);
    }
    kb.row(vec![home_button()])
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
        .filter(|b| b.copy_ref.as_ref().is_some_and(|c| c.wallet == wallet))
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
    let followed = state
        .portfolio
        .get_trader_by_wallet(wallet)
        .await?
        .filter(|t| t.active);
    let period = period_for(from);
    // Stats failure must not fail the card.
    let stats = match fetch_trader_stats(&state.http, wallet, period.as_api()).await {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!(err = format!("{e:#}"), "Failed to fetch trader stats");
            None
        }
    };
    let name = followed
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
    if let Some(t) = &followed {
        lines.push(format!(
            "📋 Copying since {}",
            t.added_at.format("%Y-%m-%d")
        ));
        let rows = state.portfolio.trader_rows().await?;
        if let Some(r) = rows.iter().find(|r| r.wallet == wallet) {
            lines.push(format!(
                "✅ {}W / ❌ {}L · PnL €{:+.2}",
                r.wins, r.losses, r.pnl
            ));
            lines.push(format!(
                "💰 Bankroll €{:.0} · 📂 {} open",
                r.bankroll, r.open
            ));
        }
    }
    Ok(Screen {
        text: lines.join("\n"),
        keyboard: trader_keyboard(wallet, from, followed.is_some(), viewer.is_owner),
    })
}

async fn positions_screen(ctx: &ScreenCtx<'_>, wallet: &str, from: Origin) -> Result<Screen> {
    let back = Route::Trader {
        wallet: wallet.to_string(),
        from,
    };
    let back_kb = |kb: Keyboard| kb.row(vec![Button::cb("◀ Back", back.to_data())]);
    let followed = ctx
        .state
        .portfolio
        .get_trader_by_wallet(wallet)
        .await?
        .filter(|t| t.active);
    let Some(t) = followed else {
        return Ok(Screen {
            text: "Not following this trader.".to_string(),
            keyboard: back_kb(Keyboard::new()),
        });
    };
    let name = t
        .username
        .unwrap_or_else(|| short_wallet(wallet).to_string());
    let bets = bets_for_wallet(ctx.state.portfolio.open_bets().await?, wallet);
    let total = bets.len();
    let cap = PAGE_SIZE * 2;
    let text = if bets.is_empty() {
        format!("📂 <b>{}</b>\n\nNo open copies.", html::escape(&name))
    } else {
        format!(
            "📂 <b>{}</b>\n\n{}",
            html::escape(&name),
            if total > cap {
                format!("{total} open, showing {cap} of {total} — tap one for details.")
            } else {
                format!("{total} open — tap one for details.")
            }
        )
    };
    let shown: Vec<Bet> = bets.into_iter().take(cap).collect();
    Ok(Screen {
        text,
        keyboard: back_kb(bet_buttons(Keyboard::new(), &shown)),
    })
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
        text: format!(
            "Unfollow {}? Their {open} open {} stay open.",
            html::escape(&name),
            if open == 1 { "copy" } else { "copies" }
        ),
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
    })
}

/// Render a route for a viewer.
pub async fn render(route: &Route, viewer: &Viewer, ctx: &ScreenCtx<'_>) -> Result<Screen> {
    let state = ctx.state;
    match route {
        Route::Home => Ok(home_screen(viewer)),
        Route::Stats => Ok(Screen {
            text: state.portfolio.stats_summary_copy().await?,
            keyboard: back_home(),
        }),
        Route::Copies { page } => {
            let bets: Vec<Bet> = state
                .portfolio
                .open_bets()
                .await?
                .into_iter()
                .filter(|b| b.strategy.starts_with("copy:"))
                .collect();
            let total = bets.len();
            let page = (*page).min(page_count(total) - 1);
            let slice: Vec<Bet> = bets
                .into_iter()
                .skip(page * PAGE_SIZE)
                .take(PAGE_SIZE)
                .collect();
            Ok(Screen {
                text: copies_page_text(total, page),
                keyboard: copies_page_keyboard(&slice, total, page),
            })
        }
        Route::Bet {
            id,
            expanded,
            alert,
        } => match state.portfolio.bet_by_id(*id).await? {
            Some(bet) => {
                let price = if bet.resolved {
                    None
                } else {
                    state.portfolio.current_yes_price(&bet.market_id).await
                };
                Ok(bet_screen(&bet, *expanded, *alert, price))
            }
            None => Err(BetMissing.into()),
        },
        Route::Traders => {
            let rows = state.portfolio.trader_rows().await?;
            let text = if rows.is_empty() {
                polymarket_common::format::format_traders(&rows)
            } else {
                format!(
                    "👥 <b>Followed traders</b>\n\n{} followed — tap one for details.",
                    rows.len()
                )
            };
            Ok(Screen {
                text,
                keyboard: traders_keyboard(&rows),
            })
        }
        Route::Leaderboard(p) => {
            let rows = state.leaderboard.get(&state.http, *p).await?;
            let title = match p {
                Period::Day => "Today",
                Period::Month => "This month",
                Period::All => "All time",
            };
            Ok(Screen {
                text: format!(
                    "🏆 <b>Leaderboard</b> — {title}\n\nTop {LEADERBOARD_TOP} by PnL. Tap a trader for details."
                ),
                keyboard: leaderboard_keyboard(*p, &rows),
            })
        }
        // Follow and Unfollow{confirm:true} are applied by `handle_tap` first.
        Route::Trader { wallet, from }
        | Route::Follow { wallet, from }
        | Route::Unfollow {
            wallet,
            from,
            confirm: true,
        } => trader_screen(ctx, viewer, wallet, *from).await,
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
            })
        }
        Route::Subscribers => {
            let rows = state
                .portfolio
                .list_subscribers(state.notifier.bot_kind())
                .await?;
            Ok(Screen {
                text: format_subscribers(&rows),
                keyboard: Keyboard::new().row(vec![Button::cb("◀ Admin", Route::Admin.to_data())]),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        });
        b
    }

    #[test]
    fn bet_screen_back_row_only_outside_alerts_and_trader_always() {
        let b = copy_bet();
        let trader = format!("v1:tr:{W}:f");
        let list = bet_screen(&b, true, false, None);
        assert!(datas(&list.keyboard).contains(&"v1:cp:0".to_string()));
        assert!(datas(&list.keyboard).contains(&trader));
        let alert = bet_screen(&b, true, true, None);
        assert!(!datas(&alert.keyboard).contains(&"v1:cp:0".to_string()));
        assert!(datas(&alert.keyboard).contains(&trader));
        assert!(datas(&alert.keyboard).contains(&"v1:bet:5:a".to_string()));
        assert!(texts(&alert.keyboard).contains(&"👤 alice".to_string()));
    }

    #[test]
    fn bet_screen_shows_live_line_when_price_known() {
        let b = copy_bet();
        assert!(
            bet_screen(&b, false, false, Some(0.5))
                .text
                .contains("Now 50.0¢ · PnL +€0.90")
        );
    }

    #[test]
    fn home_admin_only_for_owner() {
        assert!(!datas(&home_keyboard(&viewer(false))).contains(&"v1:admin".to_string()));
        assert!(datas(&home_keyboard(&viewer(true))).contains(&"v1:admin".to_string()));
    }

    #[test]
    fn non_owner_unfollowed_has_no_follow_button() {
        let kb = trader_keyboard(W, Origin::Followed, false, false);
        assert!(!datas(&kb).iter().any(|d| d.starts_with("v1:fo:")));
        assert!(!datas(&kb).iter().any(|d| d.starts_with("v1:pos:")));
        assert!(texts(&kb).contains(&"🔗 Profile".to_string()));
    }

    #[test]
    fn owner_followed_has_unfollow_and_positions() {
        let kb = trader_keyboard(W, Origin::Lb(Period::Day), true, true);
        let d = datas(&kb);
        assert!(d.contains(&format!("v1:uf:{W}:ld")));
        assert!(d.contains(&format!("v1:pos:{W}:ld")));
        assert!(!d.iter().any(|x| x.starts_with("v1:fo:")));
        assert!(d.contains(&"v1:lb:d".to_string()));
    }

    #[test]
    fn owner_unfollowed_has_follow_only() {
        let kb = trader_keyboard(W, Origin::Digest, false, true);
        let d = datas(&kb);
        assert!(d.contains(&format!("v1:fo:{W}:g")));
        assert!(!d.iter().any(|x| x.starts_with("v1:uf:")));
        assert!(d.contains(&"v1:home".to_string()));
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
        assert_eq!(back_route(Origin::Digest), Route::Home);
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
        assert!(texts(&kb).contains(&"#1 a<b> · $2K".to_string()));
        assert!(datas(&kb).contains(&format!("v1:tr:{W}:lm")));
    }

    #[test]
    fn copies_nav_and_empty_text() {
        let kb = copies_page_keyboard(&[], 17, 0);
        assert!(datas(&kb).contains(&"v1:cp:1".to_string()));
        assert!(!texts(&kb).contains(&"◀".to_string()));
        assert!(copies_page_text(0, 0).contains("No open copy-trade positions"));
        assert!(copies_page_text(17, 1).contains("2/3"));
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
