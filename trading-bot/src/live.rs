use anyhow::Result;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::{RwLock, mpsc};

use crate::config::AppConfig;
use crate::cycles;
use crate::scanner::ws::{ActivityAlert, MarketWatcher};
use crate::state::{AppState, ScanStats};
use crate::strategy::StrategyProfile;
use crate::telegram::notifier::{BotKind, TelegramNotifier};
use polymarket_common::metrics;
use polymarket_common::polymarket::PolymarketClient;
use polymarket_common::runtime::{self, BotProfile, Broadcaster, shutdown_signal};
use polymarket_common::telegram::html;

pub async fn run_live(cfg: Arc<AppConfig>) -> Result<()> {
    tracing::info!(
        bet_scan_interval_mins = cfg.bet_scan_interval_mins,
        housekeeping_interval_mins = cfg.scan_interval_mins,
        "Polymarket Signal Bot starting (dual-loop)..."
    );

    // Start Prometheus metrics server and tokio runtime collector
    metrics::init(cfg.metrics_port);
    let runtime_monitor = tokio_metrics::RuntimeMonitor::new(&tokio::runtime::Handle::current());
    metrics::spawn_tokio_collector(runtime_monitor);

    let notifier = Arc::new(TelegramNotifier::new(
        &cfg.telegram_bot_token,
        &cfg.telegram_chat_id,
        BotKind::Trading,
    ));
    runtime::publish_profile(
        &notifier,
        &BotProfile {
            commands: &[
                ("start", "Main menu"),
                ("stats", "Portfolio statistics"),
                ("open", "Open positions"),
                ("brier", "Model calibration (Brier)"),
                ("health", "Bot health"),
                ("help", "Help"),
            ],
            owner_commands: &[],
            description: "Polymarket signals from an ML model, with live results.",
            short_description: "Polymarket ML signals & results",
        },
    )
    .await;
    let Some((portfolio, pool)) =
        runtime::connect_portfolio(&cfg.database_url, &notifier, "Signal Bot").await?
    else {
        return Ok(());
    };

    // Short-timeout client for interactive lookups (commands, backfill):
    // a slow Gamma must not stall a Telegram reply.
    let quick_pm = PolymarketClient::new(Duration::from_secs(5))?;

    // Backfill URLs for any bets that were placed before the url column existed
    if let Err(e) = portfolio.backfill_urls(&quick_pm).await {
        tracing::warn!(err = format!("{e:#}"), "URL backfill failed (non-fatal)");
    }

    let scanner = crate::scanner::live::LiveScanner::new(&cfg, pool)
        .await
        .expect("failed to init scanner");

    let strategies = StrategyProfile::load_from_env(&cfg.strategies)?;
    let strategy_names: Vec<String> = strategies.iter().map(|s| s.name.clone()).collect();
    portfolio
        .init_strategy_bankrolls(&strategy_names, cfg.strategy_bankroll)
        .await?;
    let strat_names: Vec<&str> = strategies.iter().map(|s| s.name.as_str()).collect();
    tracing::info!(strategies = ?strat_names, "Strategies loaded");

    let open_bets = portfolio.open_bets().await?;
    let resolved = portfolio.resolved_bets().await?;
    let starting = portfolio.starting_bankroll().await?;
    let num_strategies = strategies.len() as f64;
    let starting_per_strat = if num_strategies > 0.0 {
        starting / num_strategies
    } else {
        0.0
    };

    let mut strat_lines = Vec::new();
    let mut total_bankroll = 0.0_f64;
    for strat in strategies.iter() {
        let s_bankroll = portfolio.strategy_bankroll(&strat.name).await?;
        let s_open = open_bets
            .iter()
            .filter(|b| b.strategy == strat.name)
            .count();
        let s_resolved: Vec<_> = resolved
            .iter()
            .filter(|b| b.strategy == strat.name)
            .collect();
        let s_wins = s_resolved.iter().filter(|b| b.won == Some(true)).count();
        let s_losses = s_resolved.iter().filter(|b| b.won == Some(false)).count();
        let s_pnl: f64 = s_resolved.iter().filter_map(|b| b.pnl).sum();
        let s_roi = if starting_per_strat > 0.0 {
            (s_bankroll - starting_per_strat) / starting_per_strat * 100.0
        } else {
            0.0
        };
        total_bankroll += s_bankroll;
        strat_lines.push(format!(
            "{} <b>{}</b>: <code>€{:.2}</code> ({:+.1}%) | PnL <code>€{:+.2}</code> | {}W/{}L | {} open",
            strat.label(),
            html::escape(&strat.name),
            s_bankroll,
            s_roi,
            s_pnl,
            s_wins,
            s_losses,
            s_open,
        ));
    }

    let total_pnl: f64 = resolved.iter().filter_map(|b| b.pnl).sum();
    let total_roi = if starting > 0.0 {
        (total_bankroll - starting) / starting * 100.0
    } else {
        0.0
    };
    metrics::record_total_bankroll(total_bankroll);
    metrics::record_open_bets(open_bets.len() as u64);

    let version = env!("CARGO_PKG_VERSION");
    let build_tag = env!("BUILD_TAG");
    let changelog = env!("BUILD_CHANGELOG");
    let version_line = if !build_tag.is_empty() && format!("v{version}") != build_tag {
        format!(
            "<code>v{version}</code> (since {})",
            html::escape(build_tag)
        )
    } else {
        format!("<code>v{version}</code>")
    };

    let changelog_section = if changelog == "No changes since last release" {
        String::new()
    } else {
        format!("\n\n📝 <b>Changes:</b>\n{}", html::escape(changelog))
    };

    let _ = notifier
        .send(&format!(
            "🤖 <b>Polymarket Signal Bot</b> {version_line}\
             {changelog_section}\n\n\
             💰 Bankroll: <code>€{total_bankroll:.2}</code> (started: <code>€{starting:.2}</code>)\n\
             💵 PnL: <code>€{total_pnl:+.2}</code> | ROI: <code>{total_roi:+.1}%</code>\n\
             📊 Open: {open_count} | Record: {wins}W/{losses}L\n\n\
             {strat_details}\n\n\
             ⚙️ <b>Config:</b>\n\
             ⏱ Bet scan: every {bet_min}min | News: {news_status} | HK: every {hk_min}min\n\
             🎯 Max {max_sig} signals/day (per strategy) | Kelly: {kelly:.0}%\n\
             🔍 Min edge: {edge:.0}% | Min volume: ${vol:.0}\n\
             🧠 Pipeline: {pipeline}\n\
             🛑 Stop-loss: {sl:.0}% | Exit: {exit_days}d before expiry",
            open_count = open_bets.len(),
            wins = resolved.iter().filter(|b| b.won == Some(true)).count(),
            losses = resolved.iter().filter(|b| b.won == Some(false)).count(),
            strat_details = strat_lines.join("\n"),
            bet_min = cfg.bet_scan_interval_mins,
            news_status = if cfg.news_enabled {
                format!("every {}min", cfg.news_scan_interval_mins)
            } else {
                "disabled".to_string()
            },
            hk_min = cfg.scan_interval_mins,
            max_sig = strategies
                .iter()
                .map(|s| s.max_signals_per_day)
                .max()
                .unwrap_or(0),
            kelly = cfg.kelly_fraction * 100.0,
            edge = cfg.min_effective_edge * 100.0,
            vol = cfg.min_volume,
            pipeline = if cfg.model_sidecar_url.is_empty() {
                format!(
                    "XGBoost → Bayesian (LLM fallback: <code>{}</code> {}-agent)",
                    html::escape(&cfg.llm_model),
                    cfg.consensus_agents
                )
            } else {
                format!(
                    "Ensemble sidecar → Bayesian (LLM fallback: <code>{}</code> {}-agent)",
                    html::escape(&cfg.llm_model),
                    cfg.consensus_agents
                )
            },
            sl = cfg.stop_loss_pct * 100.0,
            exit_days = cfg.exit_days_before_expiry,
        ))
        .await;

    let state = Arc::new(AppState {
        cfg: Arc::clone(&cfg),
        portfolio: Arc::clone(&portfolio),
        notifier: Arc::clone(&notifier),
        broadcaster: Broadcaster::start(Arc::clone(&portfolio), Arc::clone(&notifier)),
        scanner,
        strategies,
        stats: ScanStats::default(),
        quick_pm,
        started: std::time::Instant::now(),
    });

    // Spawn housekeeping loop (resolution checks, daily reports)
    let hk_state = Arc::clone(&state);
    // Alert if model age exceeds retrain interval + 60 min buffer for the retrain itself
    let hk_retrain_max_secs = (cfg.retrain_interval_hours * 3600 + 60 * 60) as f64;
    let housekeeping = tokio::spawn(async move {
        let every = Duration::from_secs(hk_state.cfg.scan_interval_mins * 60);
        let mut retrain = RetrainWatch::new(hk_retrain_max_secs);
        loop {
            runtime::tick("Housekeeping cycle", every, async {
                let hk_start = std::time::Instant::now();
                let r = cycles::housekeeping_cycle(&hk_state).await;
                // Check model retrain status every housekeeping cycle
                if let Some(age) = hk_state.scanner.model_age_secs().await {
                    match retrain.observe(age) {
                        RetrainEvent::Retrained => {
                            let h = (age / 3600.0) as u64;
                            let m = ((age % 3600.0) / 60.0) as u64;
                            let _ = hk_state
                                .notifier
                                .send(&format!("🧠 <b>Model retrained</b> (age: {h}h {m}m)"))
                                .await;
                            tracing::info!(age_secs = age, "Model retrain detected");
                        }
                        RetrainEvent::Overdue => {
                            let _ = hk_state
                                .notifier
                                .send("⚠️ <b>Model retrain overdue</b> — sidecar may have failed")
                                .await;
                            tracing::warn!(age_secs = age, "Model retrain overdue");
                        }
                        RetrainEvent::None => {}
                    }
                }
                metrics::record_duration("bot_housekeeping_duration_seconds", hk_start.elapsed());
                r
            })
            .await;
        }
    });

    // Spawn bet scanning loop (market scoring + betting, always on)
    let bs_state = Arc::clone(&state);
    let bet_scan = tokio::spawn(async move {
        let every = Duration::from_secs(bs_state.cfg.bet_scan_interval_mins * 60);
        let mut seen_headlines = std::collections::HashSet::new();
        loop {
            runtime::tick("Bet scan cycle", every, async {
                let scan_start = std::time::Instant::now();
                let r = cycles::bet_scan_cycle(&bs_state, &mut seen_headlines).await;
                metrics::record_duration("bot_scan_duration_seconds", scan_start.elapsed());
                r
            })
            .await;
        }
    });

    // Telegram commands and button taps
    let cmd_state = Arc::clone(&state);
    let command_loop = tokio::spawn(runtime::run_update_loop(
        Arc::clone(&notifier),
        Arc::clone(&portfolio),
        move |update| {
            let st = Arc::clone(&cmd_state);
            async move { crate::telegram::commands::handle_update(&st, update).await }
        },
    ));

    // --- WebSocket price watcher ---
    let (alert_tx, alert_rx) = mpsc::channel::<ActivityAlert>(100);

    // Shared token→market_id mapping (refreshed periodically)
    let token_map: Arc<RwLock<HashMap<String, String>>> = Arc::new(RwLock::new(HashMap::new()));

    let ws_watcher = Arc::new(MarketWatcher::new(
        alert_tx, 0.03,  // 3% price move triggers alert
        500.0, // $500+ trade triggers alert
    ));

    // Spawn websocket connection
    let ws_watcher_run = Arc::clone(&ws_watcher);
    let ws_loop = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_secs(15)).await;
        ws_watcher_run.run().await;
    });

    // Spawn token refresh loop — updates subscriptions every 30min
    let ws_tokens = Arc::clone(&ws_watcher.tokens);
    let ws_state = Arc::clone(&state);
    let ws_token_map = Arc::clone(&token_map);
    let ws_refresh = tokio::spawn(async move {
        loop {
            match ws_state.scanner.eligible_token_ids().await {
                Ok(pairs) => {
                    let mut map = ws_token_map.write().await;
                    map.clear();
                    let mut tokens = Vec::with_capacity(pairs.len());
                    for (token, market_id) in &pairs {
                        map.insert(token.clone(), market_id.clone());
                        tokens.push(token.clone());
                    }
                    drop(map);

                    *ws_tokens.write().await = tokens;
                    tracing::info!(count = pairs.len(), "Refreshed WS token subscriptions");
                }
                Err(e) => {
                    tracing::warn!(err = format!("{e:#}"), "Failed to refresh WS tokens");
                }
            }
            tokio::time::sleep(Duration::from_secs(30 * 60)).await;
        }
    });

    // Spawn model age metric poller — records sidecar model age every 60s
    let ma_state = Arc::clone(&state);
    tokio::spawn(async move {
        loop {
            let age = ma_state.scanner.model_age_secs().await;
            polymarket_common::metrics::record_model_status(age);
            tokio::time::sleep(Duration::from_secs(60)).await;
        }
    });

    // Spawn alert processing loop — runs XGBoost on markets triggered by WS
    let alert_loop = tokio::spawn(cycles::alert_loop(
        Arc::clone(&state),
        alert_rx,
        Arc::clone(&token_map),
    ));

    tokio::select! {
        _ = shutdown_signal() => {
            tracing::info!("Shutdown signal received, stopping gracefully...");
        }
        r = housekeeping => {
            tracing::error!("Housekeeping loop exited: {:?}", r);
        }
        r = bet_scan => {
            tracing::error!("Bet scan loop exited: {:?}", r);
        }
        r = command_loop => {
            tracing::error!("Command loop exited: {:?}", r);
        }
        r = ws_loop => {
            tracing::error!("WebSocket loop exited: {:?}", r);
        }
        r = ws_refresh => {
            tracing::error!("WS refresh loop exited: {:?}", r);
        }
        r = alert_loop => {
            tracing::error!("Alert processing loop exited: {:?}", r);
        }
    }

    tracing::info!("Sending shutdown notification...");
    let _ = notifier.send("🛑 Bot shutting down gracefully").await;

    Ok(())
}

/// What a new model-age reading means.
#[derive(Debug, PartialEq)]
enum RetrainEvent {
    None,
    /// Age dropped: the sidecar swapped in a fresh model.
    Retrained,
    /// Age passed the limit (reported once until the next retrain).
    Overdue,
}

/// Tracks sidecar model age across housekeeping cycles.
struct RetrainWatch {
    max_age_secs: f64,
    last_age: f64,
    overdue_alerted: bool,
}

impl RetrainWatch {
    fn new(max_age_secs: f64) -> Self {
        Self {
            max_age_secs,
            last_age: 0.0,
            overdue_alerted: false,
        }
    }

    fn observe(&mut self, age: f64) -> RetrainEvent {
        let ev = if self.last_age > 0.0 && age < self.last_age {
            self.overdue_alerted = false;
            RetrainEvent::Retrained
        } else if age > self.max_age_secs && !self.overdue_alerted {
            self.overdue_alerted = true;
            RetrainEvent::Overdue
        } else {
            RetrainEvent::None
        };
        self.last_age = age;
        ev
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retrain_watch_first_reading_is_quiet() {
        let mut w = RetrainWatch::new(100.0);
        assert_eq!(w.observe(50.0), RetrainEvent::None);
    }

    #[test]
    fn retrain_watch_detects_age_drop() {
        let mut w = RetrainWatch::new(100.0);
        w.observe(50.0);
        assert_eq!(w.observe(10.0), RetrainEvent::Retrained);
    }

    #[test]
    fn retrain_watch_overdue_once_until_retrain() {
        let mut w = RetrainWatch::new(100.0);
        assert_eq!(w.observe(150.0), RetrainEvent::Overdue);
        assert_eq!(w.observe(160.0), RetrainEvent::None);
        assert_eq!(w.observe(5.0), RetrainEvent::Retrained);
        assert_eq!(w.observe(200.0), RetrainEvent::Overdue);
    }
}
