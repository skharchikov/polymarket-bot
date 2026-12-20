use anyhow::Result;
use std::sync::Arc;
use std::time::Duration;

use crate::config::CopyTradingConfig;
use crate::cycles;
use crate::scanner::copy_trader::{CopyTraderMonitor, refresh_followed_trader_stats};
use crate::scanner::leaderboard_cache::{LEADERBOARD_TTL, LeaderboardCache};
use crate::state::AppState;
use crate::telegram::notifier::{BotKind, TelegramNotifier};
use polymarket_common::metrics;
use polymarket_common::polymarket::{CLOB_API, GAMMA_API, PolymarketClient};
use polymarket_common::runtime::{self, BotProfile, Broadcaster, shutdown_signal};

const TRADER_STATS_INTERVAL: Duration = Duration::from_secs(30 * 60);

pub async fn run_live(cfg: Arc<CopyTradingConfig>) -> Result<()> {
    tracing::info!(
        interval_mins = cfg.copy_trade_interval_mins,
        "Copy Trading Bot starting..."
    );

    // Start Prometheus metrics server
    metrics::init(cfg.metrics_port);

    let notifier = Arc::new(TelegramNotifier::new(
        &cfg.telegram_bot_token,
        &cfg.telegram_chat_id,
        BotKind::Copy,
    ));
    runtime::publish_profile(
        &notifier,
        &BotProfile {
            commands: &[
                ("start", "Main menu"),
                ("stats", "Portfolio statistics"),
                ("copy", "Copied positions"),
                ("traders", "Followed traders"),
                ("leaderboard", "Top traders"),
                ("help", "Help"),
            ],
            owner_commands: &[
                ("follow", "Follow a trader (owner)"),
                ("unfollow", "Unfollow a trader (owner)"),
                ("subscribers", "List subscribers (owner)"),
            ],
            description: "Copies top Polymarket traders and reports every trade.",
            short_description: "Polymarket copy-trading results",
        },
    )
    .await;
    let Some((portfolio, _pool)) =
        runtime::connect_portfolio(&cfg.database_url, &notifier, "Copy Trading Bot").await?
    else {
        return Ok(());
    };

    let monitor = Arc::new(CopyTraderMonitor::new(
        reqwest::Client::builder()
            .timeout(Duration::from_secs(15))
            .build()
            .expect("failed to build HTTP client"),
    ));

    let _ = notifier
        .send(&format!(
            "👥 <b>Copy Trading Bot</b> started\n\n\
             ⏱ Poll interval: every {}min",
            cfg.copy_trade_interval_mins,
        ))
        .await;

    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .build()
        .expect("failed to build HTTP client");
    let state = Arc::new(AppState {
        portfolio: Arc::clone(&portfolio),
        notifier: Arc::clone(&notifier),
        monitor: Arc::clone(&monitor),
        cfg: Arc::clone(&cfg),
        pm: PolymarketClient::with_base_urls(http.clone(), GAMMA_API, CLOB_API),
        quick_pm: PolymarketClient::new(Duration::from_secs(5))?,
        leaderboard: LeaderboardCache::new(LEADERBOARD_TTL),
        http,
        broadcaster: Broadcaster::start(Arc::clone(&portfolio), Arc::clone(&notifier)),
    });

    // Keeps rank / PnL on trader lists and copy alerts current.
    let stats_state = Arc::clone(&state);
    tokio::spawn(async move {
        loop {
            refresh_followed_trader_stats(&stats_state.http, &stats_state.portfolio).await;
            tokio::time::sleep(TRADER_STATS_INTERVAL).await;
        }
    });

    // Telegram commands, messages and button taps
    let cmd_state = Arc::clone(&state);
    let command_loop = tokio::spawn(runtime::run_update_loop(
        Arc::clone(&notifier),
        Arc::clone(&portfolio),
        move |update| {
            let st = Arc::clone(&cmd_state);
            async move { crate::telegram::commands::handle_update(&st, update).await }
        },
    ));

    // Copy trade main loop
    let ct_state = Arc::clone(&state);
    let copy_trade_loop = tokio::spawn(async move {
        let every = Duration::from_secs(ct_state.cfg.copy_trade_interval_mins * 60);
        loop {
            runtime::tick(
                "Copy trade cycle",
                every,
                cycles::copy_trade_cycle(&ct_state),
            )
            .await;
        }
    });

    // Housekeeping loop — resolves copy bets + daily digest
    let hk_state = Arc::clone(&state);
    let housekeeping_loop = tokio::spawn(async move {
        loop {
            runtime::tick(
                "Copy housekeeping cycle",
                Duration::from_secs(5 * 60),
                async {
                    let hk = cycles::housekeeping_cycle(&hk_state).await;
                    if let Err(e) = cycles::digest::maybe_send_daily_digest(&hk_state).await {
                        tracing::warn!(err = format!("{e:#}"), "Daily digest check failed");
                    }
                    hk
                },
            )
            .await;
        }
    });

    tokio::select! {
        _ = shutdown_signal() => {
            tracing::info!("Shutdown signal received, stopping gracefully...");
        }
        r = command_loop => {
            tracing::error!("Command loop exited: {:?}", r);
        }
        r = copy_trade_loop => {
            tracing::error!("Copy trade loop exited: {:?}", r);
        }
        r = housekeeping_loop => {
            tracing::error!("Housekeeping loop exited: {:?}", r);
        }
    }

    tracing::info!("Sending shutdown notification...");
    let _ = notifier
        .send("🛑 Copy Trading Bot shutting down gracefully")
        .await;

    Ok(())
}
