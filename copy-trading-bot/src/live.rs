use anyhow::Result;
use std::sync::Arc;
use std::time::Duration;

use crate::config::CopyTradingConfig;
use crate::cycles;
use crate::scanner::copy_trader::CopyTraderMonitor;
use crate::state::AppState;
use crate::telegram::notifier::{BotKind, TelegramNotifier};
use polymarket_common::metrics;
use polymarket_common::polymarket::{CLOB_API, GAMMA_API, PolymarketClient};
use polymarket_common::runtime::{self, Broadcaster, shutdown_signal};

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
            "👥 *Copy Trading Bot* started\n\n\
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
        http,
        broadcaster: Broadcaster::start(Arc::clone(&portfolio), Arc::clone(&notifier)),
    });

    // Telegram command polling loop
    let cmd_state = Arc::clone(&state);
    let command_loop = tokio::spawn(async move {
        let st = Arc::clone(&cmd_state);
        runtime::run_command_loop(&cmd_state.notifier, &cmd_state.portfolio, move |c| {
            let st = Arc::clone(&st);
            async move {
                crate::telegram::commands::handle_command(
                    &c.cmd,
                    &c.chat_id,
                    &c.full_text,
                    c.first_name.as_deref(),
                    &st,
                )
                .await
            }
        })
        .await
    });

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
