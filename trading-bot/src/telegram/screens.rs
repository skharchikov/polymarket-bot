//! Trading-bot screens: pure keyboard/text builders plus DB-backed `render`.

use std::time::Instant;

use anyhow::Result;
use polymarket_common::format::OpenBetView;
use polymarket_common::storage::portfolio::{Bet, BetLive};
use polymarket_common::telegram::cards;
use polymarket_common::telegram::html;
use polymarket_common::telegram::keyboard::{Button, Keyboard};
use polymarket_common::telegram::screen::{Screen, Viewer};

use super::routes::Route;
use crate::live::ScanStats;
use crate::scanner::live::LiveScanner;
use crate::storage::postgres::PgPortfolio;
use crate::strategy::StrategyProfile;

pub const PAGE_SIZE: usize = 8;

/// Everything a screen may need, borrowed from the live loop.
pub struct ScreenCtx<'a> {
    pub portfolio: &'a PgPortfolio,
    pub scanner: &'a LiveScanner,
    pub strategies: &'a [StrategyProfile],
    /// Bot kind used to scope the subscriber list (`notifier.bot_kind()`).
    pub bot: &'a str,
    pub stats: &'a ScanStats,
    pub start: Instant,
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
            Button::cb("📊 Portfolio", Route::Portfolio.to_data()),
            Button::cb("🎯 Open bets", Route::Open { page: 0 }.to_data()),
        ])
        .row(vec![
            Button::cb("🧠 Model", Route::Model.to_data()),
            Button::cb("🏥 Health", Route::Health.to_data()),
        ]);
    if viewer.is_owner {
        kb = kb.row(vec![Button::cb("🛠 Admin", Route::Admin.to_data())]);
    }
    kb
}

pub fn home_screen(viewer: &Viewer) -> Screen {
    Screen {
        text: "👋 <b>Polymarket Signal Bot</b>\n\nPick a section below, or use /stats, /open, /brier, /health."
            .to_string(),
        keyboard: home_keyboard(viewer),
        footer: false,
    }
}

fn page_count(total: usize) -> usize {
    total.div_ceil(PAGE_SIZE).max(1)
}

const OPEN_TITLE: &str = "🎯 <b>Open bets</b>";

/// Text of one Open page (`page` is zero-based, already clamped).
pub fn open_page_text(views: &[OpenBetView], page: usize) -> String {
    if views.is_empty() {
        return format!("{OPEN_TITLE}\n\nNo open bets.");
    }
    cards::bets_page(OPEN_TITLE, views, page, PAGE_SIZE)
}

/// Keyboard for one Open page. `bets` is the slice shown on this page.
pub fn open_page_keyboard(bets: &[Bet], total: usize, page: usize) -> Keyboard {
    let mut kb = Keyboard::new();
    for (i, b) in bets.iter().enumerate() {
        kb = kb.row(vec![Button::cb(
            cards::bet_button_label(page * PAGE_SIZE + i + 1, b),
            Route::Bet {
                id: b.id,
                expanded: false,
                alert: false,
            }
            .to_data(),
        )]);
    }
    let mut nav = Vec::new();
    if page > 0 {
        nav.push(Button::cb("◀", Route::Open { page: page - 1 }.to_data()));
    }
    if page + 1 < page_count(total) {
        nav.push(Button::cb("▶", Route::Open { page: page + 1 }.to_data()));
    }
    if !nav.is_empty() {
        kb = kb.row(nav);
    }
    kb.row(vec![home_button()])
}

/// Bet detail screen: the shared card and (outside alert context) a back
/// button to the list.
pub fn bet_screen(bet: &Bet, expanded: bool, alert: bool, live: &BetLive) -> Screen {
    let mut s = cards::bet_card(bet, expanded, alert, live);
    if !alert {
        s.keyboard = s.keyboard.row(vec![Button::cb(
            "◀ Open bets",
            Route::Open { page: 0 }.to_data(),
        )]);
    }
    s
}

/// Admin keyboard: one pause/resume button per `(strategy, paused)`, then
/// the subscribers row and Home.
pub fn admin_keyboard(strategies: &[(&str, bool)], subscribers: usize) -> Keyboard {
    let mut kb = Keyboard::new();
    for (name, paused) in strategies {
        let btn = if *paused {
            Button::success(
                "▶ Resume",
                Route::Resume {
                    strategy: name.to_string(),
                }
                .to_data(),
            )
        } else {
            Button::danger(
                "⏸ Pause",
                Route::Pause {
                    strategy: name.to_string(),
                    confirm: false,
                }
                .to_data(),
            )
        };
        kb = kb.row(vec![btn]);
    }
    kb.row(vec![Button::cb(
        format!("👥 Subscribers ({subscribers})"),
        Route::Subscribers.to_data(),
    )])
    .row(vec![home_button()])
}

/// Two-button confirm screen keyboard.
pub fn confirm_keyboard(confirm_data: &str, cancel_data: &str) -> Keyboard {
    Keyboard::new().row(vec![
        Button::danger("✅ Confirm", confirm_data),
        Button::cb("✖ Cancel", cancel_data),
    ])
}

async fn admin_screen(ctx: &ScreenCtx<'_>) -> Result<Screen> {
    let mut rows: Vec<(String, String, bool)> = Vec::new();
    for p in ctx.strategies {
        let paused = ctx.portfolio.is_strategy_paused(&p.name).await?;
        rows.push((p.label().to_string(), p.name.clone(), paused));
    }
    let subs = ctx.portfolio.list_subscribers(ctx.bot).await?;
    let active = subs.iter().filter(|r| r.active).count();
    let mut lines = vec![html::b("🛠 Admin"), String::new()];
    for (label, name, paused) in &rows {
        let state = if *paused { "⏸ paused" } else { "▶ running" };
        lines.push(format!("{label} {} · {state}", html::escape(name)));
    }
    let pairs: Vec<(&str, bool)> = rows.iter().map(|(_, n, p)| (n.as_str(), *p)).collect();
    Ok(Screen {
        text: lines.join("\n"),
        keyboard: admin_keyboard(&pairs, active),
        footer: false,
    })
}

/// The health text (shared by `/health` and the Health screen).
pub async fn health_text(ctx: &ScreenCtx<'_>) -> String {
    use std::sync::atomic::Ordering;
    let uptime = ctx.start.elapsed();
    let hours = uptime.as_secs() / 3600;
    let mins = (uptime.as_secs() % 3600) / 60;
    let scans = ctx.stats.scans_completed.load(Ordering::Relaxed);
    let mkts = ctx.stats.markets_scanned.load(Ordering::Relaxed);
    let sigs = ctx.stats.signals_found.load(Ordering::Relaxed);
    let news = ctx.stats.news_new.load(Ordering::Relaxed);
    let model_line = match ctx.scanner.model_age_secs().await {
        Some(age) => {
            let h = (age / 3600.0) as u64;
            let m = ((age % 3600.0) / 60.0) as u64;
            format!("\n🧠 Model age: {h}h {m}m")
        }
        None => "\n🧠 Model: unavailable".to_string(),
    };
    format!(
        "🏥 <b>Bot Health</b>\n\n\
         ⏱ Uptime: {hours}h {mins}m\n\
         🔄 Scans completed: {scans}\n\
         🔍 Markets scanned: {mkts}\n\
         📡 Signals found: {sigs}\n\
         📰 News processed: {news}{model_line}",
    )
}

/// Render a route for a viewer.
pub async fn render(route: &Route, viewer: &Viewer, ctx: &ScreenCtx<'_>) -> Result<Screen> {
    match route {
        Route::Home => Ok(home_screen(viewer)),
        Route::Portfolio => Ok(Screen {
            text: ctx.portfolio.stats_summary_ml_only().await?,
            keyboard: back_home(),
            footer: false,
        }),
        Route::Model => Ok(Screen {
            text: ctx.portfolio.brier_summary().await?,
            keyboard: back_home(),
            footer: false,
        }),
        Route::Health => Ok(Screen {
            text: health_text(ctx).await,
            keyboard: back_home(),
            footer: false,
        }),
        Route::Open { page } => {
            let bets = ctx.portfolio.open_ml_bets().await?;
            let total = bets.len();
            let page = (*page).min(page_count(total) - 1);
            let prices = ctx.portfolio.yes_prices(&bets).await;
            let views: Vec<OpenBetView> = bets
                .iter()
                .zip(prices)
                .map(|(bet, current_yes_price)| OpenBetView {
                    bet,
                    current_yes_price,
                })
                .collect();
            let start = page * PAGE_SIZE;
            let shown = &bets[start..(start + PAGE_SIZE).min(total)];
            Ok(Screen {
                text: open_page_text(&views, page),
                keyboard: open_page_keyboard(shown, total, page),
                footer: false,
            })
        }
        Route::Bet {
            id,
            expanded,
            alert,
        } => match ctx.portfolio.bet_by_id(*id).await? {
            Some(bet) => {
                let max_signals = ctx
                    .strategies
                    .iter()
                    .find(|s| s.name == bet.strategy)
                    .map(|s| s.max_signals_per_day);
                let live = ctx.portfolio.bet_live(&bet, max_signals).await;
                Ok(bet_screen(&bet, *expanded, *alert, &live))
            }
            None => Err(BetMissing.into()),
        },
        // Pause{confirm:true} and Resume are applied by `handle_tap` before rendering.
        Route::Admin | Route::Resume { .. } | Route::Pause { confirm: true, .. } => {
            admin_screen(ctx).await
        }
        Route::Pause {
            strategy,
            confirm: false,
        } => Ok(Screen {
            text: format!(
                "Pause {}? New bets stop; open bets still exit and resolve.",
                html::escape(strategy)
            ),
            keyboard: confirm_keyboard(
                &Route::Pause {
                    strategy: strategy.clone(),
                    confirm: true,
                }
                .to_data(),
                &Route::Admin.to_data(),
            ),
            footer: false,
        }),
        Route::Subscribers => {
            let rows = ctx.portfolio.list_subscribers(ctx.bot).await?;
            Ok(Screen {
                text: polymarket_common::format::format_subscribers(&rows),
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
    use polymarket_common::telegram::keyboard::Button;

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

    #[test]
    fn bet_screen_back_row_only_outside_alerts() {
        let b = sample_bet();
        let list = bet_screen(&b, true, false, &BetLive::default());
        assert!(datas(&list.keyboard).contains(&"v1:open:0".to_string()));
        assert!(datas(&list.keyboard).contains(&"v1:bet:5".to_string()));
        let alert = bet_screen(&b, true, true, &BetLive::default());
        assert!(!datas(&alert.keyboard).contains(&"v1:open:0".to_string()));
        assert!(datas(&alert.keyboard).contains(&"v1:bet:5:a".to_string()));
    }

    #[test]
    fn home_admin_only_for_owner() {
        assert!(!datas(&home_keyboard(&viewer(false))).contains(&"v1:admin".to_string()));
        assert!(datas(&home_keyboard(&viewer(true))).contains(&"v1:admin".to_string()));
    }

    #[test]
    fn open_nav_first_page() {
        let kb = open_page_keyboard(&[], 17, 0);
        assert!(datas(&kb).contains(&"v1:open:1".to_string()));
        assert!(!texts(&kb).contains(&"◀".to_string()));
    }

    #[test]
    fn open_nav_last_page() {
        let kb = open_page_keyboard(&[], 17, 2);
        assert!(texts(&kb).contains(&"◀".to_string()));
        assert!(!texts(&kb).contains(&"▶".to_string()));
    }

    #[test]
    fn admin_keyboard_pause_and_resume() {
        let kb = admin_keyboard(&[("aggressive", false), ("balanced", true)], 3);
        let d = datas(&kb);
        assert!(d.contains(&"v1:pause:aggressive".to_string()));
        assert!(d.contains(&"v1:resume:balanced".to_string()));
        assert!(d.contains(&"v1:subs".to_string()));
        assert!(d.contains(&"v1:home".to_string()));
        assert!(texts(&kb).contains(&"👥 Subscribers (3)".to_string()));
    }

    #[test]
    fn confirm_keyboard_has_exactly_two() {
        let kb = confirm_keyboard("v1:pause:x:c", "v1:admin");
        assert_eq!(datas(&kb), vec!["v1:pause:x:c", "v1:admin"]);
    }

    #[test]
    fn open_empty_text() {
        assert!(open_page_text(&[], 0).contains("No open bets."));
    }

    #[test]
    fn open_buttons_carry_the_list_numbers() {
        let kb = open_page_keyboard(&[sample_bet()], 9, 1);
        assert!(texts(&kb).contains(&"9. 🟢 q".to_string()));
    }
}
