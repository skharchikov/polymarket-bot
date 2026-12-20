//! Telegram command dispatch: maps bot command strings to reply strings.

use std::sync::atomic::Ordering;

use crate::state::AppState;
use polymarket_common::runtime::IncomingCommand;

/// Dispatch a single Telegram command and return the reply string.
pub async fn handle_command(c: &IncomingCommand, state: &AppState) -> String {
    let cmd = c.cmd.as_str();
    let first_name = c.first_name.as_deref();
    let portfolio = state.portfolio.as_ref();
    let scanner = &state.scanner;
    let stats = &state.stats;
    let start = &state.started;
    let pm = &state.quick_pm;
    match cmd {
        "start" => {
            let name = first_name.unwrap_or("there");
            format!(
                "👋 Hi {name}! I'm the Polymarket Signal Bot.\n\n\
                 Commands:\n\
                 /stats — portfolio statistics\n\
                 /open — open positions\n\
                 /brier — model accuracy\n\
                 /health — bot health\n\
                 /help — show commands"
            )
        }
        "stats" => match portfolio.stats_summary_ml_only(pm).await {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!(err = format!("{e:#}"), "Failed to build stats");
                "⚠️ Failed to load stats".to_string()
            }
        },
        "open" => match portfolio.open_bets_summary(pm).await {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!(err = format!("{e:#}"), "Failed to build open bets");
                "⚠️ Failed to load open bets".to_string()
            }
        },
        "brier" => match portfolio.brier_summary().await {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!(err = format!("{e:#}"), "Failed to build brier");
                "⚠️ Failed to load model accuracy".to_string()
            }
        },
        "health" => {
            let uptime = start.elapsed();
            let hours = uptime.as_secs() / 3600;
            let mins = (uptime.as_secs() % 3600) / 60;
            let scans = stats.scans_completed.load(Ordering::Relaxed);
            let mkts = stats.markets_scanned.load(Ordering::Relaxed);
            let sigs = stats.signals_found.load(Ordering::Relaxed);
            let news = stats.news_new.load(Ordering::Relaxed);
            let model_line = match scanner.model_age_secs().await {
                Some(age) => {
                    let h = (age / 3600.0) as u64;
                    let m = ((age % 3600.0) / 60.0) as u64;
                    format!("\n🧠 Model age: {h}h {m}m")
                }
                None => "\n🧠 Model: unavailable".to_string(),
            };
            format!(
                "🏥 *Bot Health*\n\n\
                 ⏱ Uptime: {hours}h {mins}m\n\
                 🔄 Scans completed: {scans}\n\
                 🔍 Markets scanned: {mkts}\n\
                 📡 Signals found: {sigs}\n\
                 📰 News processed: {news}{model_line}",
            )
        }
        "help" => "📖 *Commands*\n\n\
                 /stats — portfolio statistics\n\
                 /open — open positions\n\
                 /brier — model accuracy\n\
                 /health — bot health & uptime\n\
                 /help — this message"
            .to_string(),
        _ => format!("❓ Unknown command: /{cmd}\nTry /help"),
    }
}
