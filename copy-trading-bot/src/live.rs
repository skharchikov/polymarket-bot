use anyhow::Result;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::mpsc::{self, UnboundedReceiver};

use crate::config::CopyTradingConfig;
use crate::cycles;
use crate::metrics;
use crate::scanner::copy_trader::{CopyTraderMonitor, refresh_followed_trader_stats};
use crate::scanner::leaderboard_cache::{LEADERBOARD_TTL, LeaderboardCache};
use crate::state::AppState;
use crate::storage::postgres::PgPortfolio;
use crate::telegram::notifier::{BotKind, TelegramNotifier};
use crate::telegram::screens::ScreenCtx;
use polymarket_common::telegram::html;
use polymarket_common::telegram::screen::Viewer;
use polymarket_common::telegram::update::Update;

const TRADER_STATS_INTERVAL: Duration = Duration::from_secs(30 * 60);

/// Prune worker: drains permanently-failed chat_ids from the in-memory queue and
/// deactivates them. Runs as its own task, fully separate from broadcasting.
///
/// Coalesces: on each wake it drains every batch currently queued into a single
/// `HashSet`, deduping chat_ids across broadcasts and collapsing them to one DB
/// write. Without this, a dead chat_id re-enqueued by every failing broadcast
/// would trigger a redundant (idempotent) UPDATE per occurrence.
pub async fn run_prune_worker(
    portfolio: Arc<PgPortfolio>,
    notifier: Arc<TelegramNotifier>,
    mut rx: UnboundedReceiver<Vec<String>>,
) {
    while let Some(first) = rx.recv().await {
        let mut ids: HashSet<String> = first.into_iter().collect();
        // Drain anything else already queued so duplicates collapse into one call.
        while let Ok(more) = rx.try_recv() {
            ids.extend(more);
        }
        if ids.is_empty() {
            continue;
        }
        let batch: Vec<String> = ids.into_iter().collect();
        match portfolio
            .deactivate_telegram_users(notifier.bot_kind(), &batch)
            .await
        {
            Ok(_) => tracing::info!(count = batch.len(), "Deactivated unreachable subscribers"),
            Err(e) => {
                tracing::warn!(
                    err = format!("{e:#}"),
                    count = batch.len(),
                    "Failed to deactivate pruned subscribers"
                )
            }
        }
    }
}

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
    match tokio::time::timeout(
        std::time::Duration::from_secs(10),
        notifier.set_commands(
            &[
                ("start", "Main menu"),
                ("stats", "Portfolio statistics"),
                ("copy", "Copied positions"),
                ("traders", "Followed traders"),
                ("leaderboard", "Top traders"),
                ("help", "Help"),
            ],
            &[
                ("follow", "Follow a trader (owner)"),
                ("unfollow", "Unfollow a trader (owner)"),
                ("subscribers", "List subscribers (owner)"),
            ],
        ),
    )
    .await
    {
        Ok(Ok(())) => {}
        Ok(Err(e)) => tracing::warn!(err = format!("{e:#}"), "set_commands failed (non-fatal)"),
        Err(_) => tracing::warn!("set_commands timed out after 10s (non-fatal)"),
    }
    match tokio::time::timeout(
        std::time::Duration::from_secs(10),
        notifier.set_descriptions(
            "Copies top Polymarket traders and reports every trade.",
            "Polymarket copy-trading results",
        ),
    )
    .await
    {
        Ok(Ok(())) => {}
        Ok(Err(e)) => tracing::warn!(
            err = format!("{e:#}"),
            "set_descriptions failed (non-fatal)"
        ),
        Err(_) => tracing::warn!("set_descriptions timed out after 10s (non-fatal)"),
    }
    let Some(pool) = polymarket_common::storage::connect::connect_or_alert(
        &cfg.database_url,
        &notifier,
        "Copy Trading Bot",
    )
    .await
    else {
        // Halt in place (see connect_or_alert): exiting would make Docker
        // restart us and re-alert every few minutes.
        shutdown_signal().await;
        return Ok(());
    };
    let portfolio = Arc::new(PgPortfolio::new(pool.clone()).await?);
    portfolio.run_migrations().await?;
    tracing::info!("Database connected and migrations applied");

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

    // Shared state + in-memory prune queue.
    let (fail_tx, fail_rx) = mpsc::unbounded_channel::<Vec<String>>();
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .build()
        .expect("failed to build HTTP client");
    let state = Arc::new(AppState {
        portfolio: Arc::clone(&portfolio),
        notifier: Arc::clone(&notifier),
        monitor: Arc::clone(&monitor),
        cfg: Arc::clone(&cfg),
        http,
        leaderboard: LeaderboardCache::new(LEADERBOARD_TTL),
        fail_tx,
    });

    // Prune worker — deactivates permanently-failed subscribers off the queue.
    tokio::spawn(run_prune_worker(
        Arc::clone(&portfolio),
        Arc::clone(&notifier),
        fail_rx,
    ));

    // Keeps rank / PnL on trader lists and copy alerts current.
    let stats_state = Arc::clone(&state);
    tokio::spawn(async move {
        loop {
            refresh_followed_trader_stats(&stats_state.http, &stats_state.portfolio).await;
            tokio::time::sleep(TRADER_STATS_INTERVAL).await;
        }
    });

    // Telegram command polling loop
    let cmd_state = Arc::clone(&state);
    let command_loop = tokio::spawn(async move {
        loop {
            for update in cmd_state.notifier.poll_updates().await {
                let state = Arc::clone(&cmd_state);
                tokio::spawn(async move {
                    match update {
                        Update::Command {
                            chat_id,
                            cmd,
                            username,
                            first_name,
                            text,
                        } => {
                            match state
                                .portfolio
                                .upsert_telegram_user(
                                    state.notifier.bot_kind(),
                                    &chat_id,
                                    username.as_deref(),
                                    first_name.as_deref(),
                                )
                                .await
                            {
                                Ok(true) => {
                                    let uname = username.as_deref().unwrap_or("—");
                                    let fname = first_name.as_deref().unwrap_or("—");
                                    let _ = state
                                        .notifier
                                        .send(&format!(
                                            "🆕 <b>New user joined</b>\n\n\
                                             👤 {} (@{})\n\
                                             🆔 <code>{chat_id}</code>",
                                            html::escape(fname),
                                            html::escape(uname)
                                        ))
                                        .await;
                                }
                                Ok(false) => {}
                                Err(e) => {
                                    tracing::warn!(
                                        err = format!("{e:#}"),
                                        "Failed to upsert telegram user"
                                    )
                                }
                            }

                            tracing::info!(
                                cmd = cmd.as_str(),
                                chat_id = chat_id.as_str(),
                                "Handling Telegram command"
                            );
                            if let Some(route) = crate::telegram::commands::command_route(&cmd) {
                                let viewer = Viewer {
                                    is_owner: state.notifier.is_owner(&chat_id),
                                    chat_id: chat_id.clone(),
                                };
                                let ctx = ScreenCtx { state: &state };
                                match crate::telegram::screens::render(&route, &viewer, &ctx).await
                                {
                                    Ok(screen) => {
                                        if let Err(e) =
                                            state.notifier.send_card(&chat_id, &screen, None).await
                                        {
                                            tracing::warn!(
                                                err = format!("{e:#}"),
                                                chat_id = chat_id.as_str(),
                                                "Failed to send command card"
                                            );
                                        }
                                    }
                                    Err(e) => {
                                        tracing::warn!(
                                            err = format!("{e:#}"),
                                            "Failed to render command screen"
                                        );
                                        let _ = state
                                            .notifier
                                            .send_to(&chat_id, "⚠️ Something went wrong")
                                            .await;
                                    }
                                }
                                return;
                            }
                            let reply = crate::telegram::commands::handle_command(
                                &cmd, &chat_id, &text, &state,
                            )
                            .await;

                            if let Err(e) = state.notifier.send_to(&chat_id, &reply).await {
                                tracing::warn!(
                                    err = format!("{e:#}"),
                                    chat_id = chat_id.as_str(),
                                    "Failed to reply to command"
                                );
                            }
                        }
                        Update::Text {
                            chat_id,
                            from_id,
                            text,
                            is_reply,
                        } => {
                            crate::telegram::commands::handle_text(
                                &state, &chat_id, &from_id, &text, is_reply,
                            )
                            .await;
                        }
                        Update::Tap {
                            callback_id,
                            chat_id,
                            from_id,
                            message_id,
                            data,
                        } => {
                            crate::telegram::commands::handle_tap(
                                &state,
                                &callback_id,
                                &chat_id,
                                &from_id,
                                message_id,
                                &data,
                            )
                            .await;
                        }
                    }
                });
            }
        }
    });

    // Copy trade main loop
    let ct_state = Arc::clone(&state);
    let copy_trade_loop = tokio::spawn(async move {
        loop {
            if let Err(e) = cycles::copy_trade_cycle(&ct_state).await {
                tracing::error!(err = format!("{e:#}"), "Copy trade cycle failed");
            }
            tokio::time::sleep(Duration::from_secs(
                ct_state.cfg.copy_trade_interval_mins * 60,
            ))
            .await;
        }
    });

    // Housekeeping loop — resolves copy bets + daily digest
    let hk_state = Arc::clone(&state);
    let housekeeping_loop = tokio::spawn(async move {
        loop {
            if let Err(e) = cycles::housekeeping_cycle(&hk_state).await {
                tracing::error!(err = format!("{e:#}"), "Copy housekeeping cycle failed");
            }
            if let Err(e) = cycles::digest::maybe_send_daily_digest(&hk_state).await {
                tracing::warn!(err = format!("{e:#}"), "Daily digest check failed");
            }
            tokio::time::sleep(Duration::from_secs(5 * 60)).await;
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

/// Wait for SIGINT (Ctrl-C) or SIGTERM (docker stop).
async fn shutdown_signal() {
    let ctrl_c = tokio::signal::ctrl_c();
    #[cfg(unix)]
    {
        let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("failed to register SIGTERM handler");
        tokio::select! {
            _ = ctrl_c => {}
            _ = sigterm.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        ctrl_c.await.ok();
    }
}
