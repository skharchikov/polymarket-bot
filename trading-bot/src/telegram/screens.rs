//! Trading-bot screens: pure keyboard/text builders plus DB-backed `render`.

use std::time::Instant;

use anyhow::Result;
use polymarket_common::format::truncate;
use polymarket_common::storage::portfolio::{Bet, BetSide};
use polymarket_common::telegram::cards;
use polymarket_common::telegram::html;
use polymarket_common::telegram::keyboard::{Button, Keyboard};
use polymarket_common::telegram::screen::{Screen, Viewer};

use super::routes::Route;
use crate::config::AppConfig;
use crate::live::ScanStats;
use crate::scanner::live::LiveScanner;
use crate::storage::postgres::PgPortfolio;

pub const PAGE_SIZE: usize = 8;

/// Everything a screen may need, borrowed from the live loop.
pub struct ScreenCtx<'a> {
    pub portfolio: &'a PgPortfolio,
    pub scanner: &'a LiveScanner,
    #[allow(dead_code)]
    pub cfg: &'a AppConfig,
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
    }
}

fn page_count(total: usize) -> usize {
    total.div_ceil(PAGE_SIZE).max(1)
}

/// Header text for the Open screen (`page` is zero-based, already clamped).
pub fn open_page_text(total: usize, page: usize) -> String {
    if total == 0 {
        return "🎯 <b>Open bets</b>\n\nNo open bets.".to_string();
    }
    format!(
        "🎯 <b>Open bets</b> {}/{}\n\n{} open — tap one for details.",
        page + 1,
        page_count(total),
        total
    )
}

/// Keyboard for one Open page. `bets` is the slice shown on this page.
pub fn open_page_keyboard(bets: &[Bet], total: usize, page: usize) -> Keyboard {
    let mut kb = Keyboard::new();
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

/// Bet detail screen: the shared card plus a back button to the list.
pub fn bet_screen(bet: &Bet, expanded: bool) -> Screen {
    let mut s = cards::bet_card(bet, expanded, "v1:bet");
    s.keyboard = s.keyboard.row(vec![Button::cb(
        "◀ Open bets",
        Route::Open { page: 0 }.to_data(),
    )]);
    s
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
        }),
        Route::Model => Ok(Screen {
            text: ctx.portfolio.brier_summary().await?,
            keyboard: back_home(),
        }),
        Route::Health => Ok(Screen {
            text: health_text(ctx).await,
            keyboard: back_home(),
        }),
        Route::Open { page } => {
            let bets = ctx.portfolio.open_ml_bets().await?;
            let total = bets.len();
            let page = (*page).min(page_count(total) - 1);
            let slice: Vec<Bet> = bets
                .into_iter()
                .skip(page * PAGE_SIZE)
                .take(PAGE_SIZE)
                .collect();
            Ok(Screen {
                text: open_page_text(total, page),
                keyboard: open_page_keyboard(&slice, total, page),
            })
        }
        Route::Bet { id, expanded } => match ctx.portfolio.bet_by_id(*id).await? {
            Some(bet) => Ok(bet_screen(&bet, *expanded)),
            None => Err(BetMissing.into()),
        },
        // Task 9 replaces these.
        Route::Admin => Ok(Screen {
            text: html::b("🛠 Admin"),
            keyboard: back_home(),
        }),
        Route::Pause { .. } | Route::Resume { .. } | Route::Subscribers => Ok(Screen {
            text: html::b("🛠 Admin"),
            keyboard: back_home(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
    fn open_empty_text() {
        assert!(open_page_text(0, 0).contains("No open bets."));
        assert!(open_page_text(17, 1).contains("2/3"));
    }
}
