//! Process plumbing shared by both bots: startup, shutdown, periodic loops,
//! the Telegram update loop and subscriber broadcasts.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use sqlx::PgPool;
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};

use crate::storage::connect::connect_or_alert;
use crate::storage::portfolio::Bet;
use crate::storage::postgres::{PgPortfolio, ResolvedBet};
use crate::telegram::keyboard::Button;
use crate::telegram::notifier::TelegramNotifier;
use crate::telegram::screen::{Screen, Viewer};
use crate::telegram::update::Update;
use crate::telegram::{delivery, html};

const PROFILE_TIMEOUT: Duration = Duration::from_secs(10);

/// Install the TLS provider, the tracing subscriber (default level from
/// `log_directive`, e.g. `"trading_bot=info"`, overridable via `RUST_LOG`)
/// and load `.env`. Call once, first thing in `main`.
pub fn init_process(log_directive: &str) -> Result<()> {
    // ring's provider is deprecated since rustls 0.23.48 (no post-quantum
    // key exchange). Kept on purpose: moving to aws-lc-rs is its own change.
    #[allow(deprecated)]
    rustls::crypto::ring::default_provider()
        .install_default()
        .expect("failed to install rustls CryptoProvider");

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env().add_directive(log_directive.parse()?),
        )
        // Colour codes only on a TTY — keeps `docker logs` greppable.
        .with_ansi(std::io::IsTerminal::is_terminal(&std::io::stdout()))
        .with_target(true)
        .init();

    dotenvy::dotenv().ok();
    Ok(())
}

/// Wait for SIGINT (Ctrl-C) or SIGTERM (docker stop).
pub async fn shutdown_signal() {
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

/// Connect to Postgres, build the portfolio and run migrations.
///
/// When the database stays unreachable this alerts the owner (see
/// [`connect_or_alert`]), **halts in place** until SIGTERM, and returns
/// `Ok(None)`: the caller should return straight away. Exiting instead would
/// make Docker restart the bot and re-send the alert every few minutes.
pub async fn connect_portfolio(
    database_url: &str,
    notifier: &TelegramNotifier,
    bot_name: &str,
) -> Result<Option<(Arc<PgPortfolio>, PgPool)>> {
    let Some(pool) = connect_or_alert(database_url, notifier, bot_name).await else {
        shutdown_signal().await;
        return Ok(None);
    };
    let portfolio = PgPortfolio::new(pool.clone()).await?;
    portfolio.run_migrations().await?;
    tracing::info!("Database connected and migrations applied");
    Ok(Some((Arc::new(portfolio), pool)))
}

/// One iteration of a periodic loop: await `work`, log a failure as
/// `"{name} failed"` (never propagating it), then sleep `period`.
///
/// ```ignore
/// loop {
///     runtime::tick("Bet scan cycle", every, bet_scan_cycle(&state, &mut seen)).await;
/// }
/// ```
pub async fn tick<F>(name: &str, period: Duration, work: F)
where
    F: Future<Output = Result<()>>,
{
    if let Err(e) = work.await {
        tracing::error!(err = format!("{e:#}"), "{name} failed");
    }
    tokio::time::sleep(period).await;
}

/// What Telegram shows about a bot: its command menu and descriptions.
pub struct BotProfile<'a> {
    /// `(command, description)` pairs everyone sees.
    pub commands: &'a [(&'a str, &'a str)],
    /// Extra commands listed only in the owner's chat.
    pub owner_commands: &'a [(&'a str, &'a str)],
    pub description: &'a str,
    pub short_description: &'a str,
}

/// Publish `profile` to Telegram. A failure or timeout is logged: the bot
/// works without it.
pub async fn publish_profile(notifier: &TelegramNotifier, profile: &BotProfile<'_>) {
    let commands = notifier.set_commands(profile.commands, profile.owner_commands);
    let descriptions = notifier.set_descriptions(profile.description, profile.short_description);
    for (what, result) in [
        (
            "commands",
            tokio::time::timeout(PROFILE_TIMEOUT, commands).await,
        ),
        (
            "descriptions",
            tokio::time::timeout(PROFILE_TIMEOUT, descriptions).await,
        ),
    ] {
        match result {
            Ok(Ok(())) => {}
            Ok(Err(e)) => tracing::warn!(err = format!("{e:#}"), "Setting bot {what} failed"),
            Err(_) => tracing::warn!("Setting bot {what} timed out"),
        }
    }
}

/// Owner notification sent when a chat talks to the bot for the first time.
pub fn new_user_message(chat_id: &str, username: Option<&str>, first_name: Option<&str>) -> String {
    format!(
        "🆕 <b>New user joined</b>\n\n\
         👤 {} (@{})\n\
         🆔 <code>{chat_id}</code>",
        html::escape(first_name.unwrap_or("—")),
        html::escape(username.unwrap_or("—")),
    )
}

/// Record who sent a command, telling the owner about a brand-new user.
async fn record_user(notifier: &TelegramNotifier, portfolio: &PgPortfolio, update: &Update) {
    let Update::Command {
        chat_id,
        cmd,
        username,
        first_name,
        ..
    } = update
    else {
        return;
    };
    tracing::info!(cmd, chat_id, "Handling Telegram command");
    let (username, first_name) = (username.as_deref(), first_name.as_deref());
    match portfolio
        .upsert_telegram_user(notifier.bot_kind(), chat_id, username, first_name)
        .await
    {
        Ok(true) => {
            let _ = notifier
                .send(&new_user_message(chat_id, username, first_name))
                .await;
        }
        Ok(false) => {}
        Err(e) => tracing::warn!(err = format!("{e:#}"), "Failed to upsert telegram user"),
    }
}

/// Long-poll Telegram forever, running `handle` for each update in its own
/// task so a slow reply never delays another chat.
pub async fn run_update_loop<H, Fut>(
    notifier: Arc<TelegramNotifier>,
    portfolio: Arc<PgPortfolio>,
    handle: H,
) -> !
where
    H: Fn(Update) -> Fut,
    Fut: Future<Output = ()> + Send + 'static,
{
    loop {
        for update in notifier.poll_updates().await {
            let (n, p) = (Arc::clone(&notifier), Arc::clone(&portfolio));
            let seen = update.clone();
            let handled = handle(update);
            tokio::spawn(async move {
                record_user(&n, &p, &seen).await;
                handled.await;
            });
        }
    }
}

/// Send a rendered screen to a chat, or a short apology when rendering failed.
pub async fn reply_screen(notifier: &TelegramNotifier, chat_id: &str, screen: Result<Screen>) {
    match screen {
        Ok(screen) => {
            if let Err(e) = notifier.send_card(chat_id, &screen, None).await {
                tracing::warn!(err = %e, chat_id, "Failed to send command card");
            }
        }
        Err(e) => {
            tracing::warn!(err = format!("{e:#}"), "Failed to render command screen");
            reply_text(notifier, chat_id, "⚠️ Something went wrong").await;
        }
    }
}

/// Send a text reply to a chat; a failure is logged.
pub async fn reply_text(notifier: &TelegramNotifier, chat_id: &str, text: &str) {
    if let Err(e) = notifier.send_to(chat_id, text).await {
        tracing::warn!(
            err = format!("{e:#}"),
            chat_id,
            "Failed to reply to command"
        );
    }
}

/// Sends to the owner and every active subscriber. Chats that permanently
/// fail (blocked, not found) are queued to a background worker that
/// deactivates them, so a broadcast never waits on that DB write.
pub struct Broadcaster {
    portfolio: Arc<PgPortfolio>,
    notifier: Arc<TelegramNotifier>,
    fail_tx: UnboundedSender<Vec<String>>,
}

impl Broadcaster {
    /// Build the broadcaster and spawn its prune worker.
    pub fn start(portfolio: Arc<PgPortfolio>, notifier: Arc<TelegramNotifier>) -> Self {
        let (fail_tx, fail_rx) = mpsc::unbounded_channel();
        let (p, n) = (Arc::clone(&portfolio), Arc::clone(&notifier));
        tokio::spawn(prune_worker(fail_rx, move |batch: Vec<String>| {
            let (p, n) = (Arc::clone(&p), Arc::clone(&n));
            async move {
                p.deactivate_telegram_users(n.bot_kind(), &batch).await?;
                Ok(())
            }
        }));
        Self {
            portfolio,
            notifier,
            fail_tx,
        }
    }

    /// Queue unreachable chats for the prune worker. Non-blocking: if the
    /// worker is gone, the next broadcast detects them again.
    fn prune(&self, failed: Vec<String>) {
        if !failed.is_empty() {
            let _ = self.fail_tx.send(failed);
        }
    }

    /// Send the owner and all active subscribers the screen `render` makes for them.
    pub async fn broadcast_card(&self, render: impl Fn(&Viewer) -> Screen) {
        let subs = self
            .portfolio
            .telegram_subscribers(self.notifier.bot_kind())
            .await
            .unwrap_or_else(|e| {
                tracing::warn!(err = format!("{e:#}"), "Failed to load subscribers");
                Vec::new()
            });
        let resp = self.notifier.broadcast_card(&subs, render).await;
        self.prune(resp.failed);
    }

    /// Announce a new bet; see [`delivery::broadcast_bet_alert`].
    pub async fn bet_alert(
        &self,
        bet_id: i32,
        kind: &str,
        max_signals: Option<usize>,
        extra: impl Fn(&Bet, &Viewer) -> Option<Vec<Button>>,
    ) {
        match delivery::broadcast_bet_alert(
            &self.notifier,
            &self.portfolio,
            bet_id,
            kind,
            max_signals,
            extra,
        )
        .await
        {
            Ok(failed) => self.prune(failed),
            Err(e) => tracing::warn!(
                err = format!("{e:#}"),
                bet_id,
                kind,
                "Bet alert delivery failed"
            ),
        }
    }

    /// Announce a closed bet; see [`delivery::deliver_close`].
    pub async fn close(
        &self,
        kind: &str,
        r: &ResolvedBet,
        exit_price: Option<f64>,
        extra: Option<&str>,
        gif: Option<&str>,
    ) {
        let failed = delivery::deliver_close(
            &self.notifier,
            &self.portfolio,
            kind,
            r,
            exit_price,
            extra,
            gif,
        )
        .await;
        self.prune(failed);
    }

    /// Send only to the owner — operational noise subscribers don't need.
    pub async fn notify_owner(&self, message: &str) {
        if let Err(e) = self.notifier.send(message).await {
            tracing::warn!(err = format!("{e:#}"), "Failed to send owner-only message");
        }
    }
}

/// Drain permanently-failed chat ids and deactivate them. Every wake drains
/// all batches already queued into one deduplicated call, so a dead chat
/// re-reported by many broadcasts costs one write. Returns when every sender
/// is dropped.
pub async fn prune_worker<D, Fut>(mut rx: UnboundedReceiver<Vec<String>>, mut deactivate: D)
where
    D: FnMut(Vec<String>) -> Fut,
    Fut: Future<Output = Result<()>>,
{
    while let Some(first) = rx.recv().await {
        let mut ids: HashSet<String> = first.into_iter().collect();
        while let Ok(more) = rx.try_recv() {
            ids.extend(more);
        }
        if ids.is_empty() {
            continue;
        }
        let batch: Vec<String> = ids.into_iter().collect();
        let count = batch.len();
        match deactivate(batch).await {
            Ok(()) => tracing::info!(count, "Deactivated unreachable subscribers"),
            Err(e) => tracing::warn!(
                err = format!("{e:#}"),
                count,
                "Failed to deactivate pruned subscribers"
            ),
        }
    }
}

#[cfg(test)]
mod tests;
