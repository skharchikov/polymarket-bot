//! Process plumbing shared by both bots: startup, shutdown, periodic loops,
//! the Telegram command loop and subscriber broadcasts.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use sqlx::PgPool;
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};

use crate::storage::connect::connect_or_alert;
use crate::storage::postgres::PgPortfolio;
use crate::telegram::notifier::TelegramNotifier;

/// How often the command loop polls Telegram for updates.
const COMMAND_POLL_INTERVAL: Duration = Duration::from_secs(3);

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

/// One Telegram command, as polled from the bot API.
#[derive(Debug, Clone, PartialEq)]
pub struct IncomingCommand {
    pub chat_id: String,
    /// Command name without the slash, e.g. `"stats"`.
    pub cmd: String,
    pub username: Option<String>,
    pub first_name: Option<String>,
    /// The whole message text, including arguments.
    pub full_text: String,
}

impl From<(String, String, Option<String>, Option<String>, String)> for IncomingCommand {
    fn from(t: (String, String, Option<String>, Option<String>, String)) -> Self {
        Self {
            chat_id: t.0,
            cmd: t.1,
            username: t.2,
            first_name: t.3,
            full_text: t.4,
        }
    }
}

/// Owner notification sent when a chat talks to the bot for the first time.
pub fn new_user_message(c: &IncomingCommand) -> String {
    let uname = c.username.as_deref().unwrap_or("—");
    let fname = c.first_name.as_deref().unwrap_or("—");
    format!(
        "🆕 *New user joined*\n\n\
         👤 {fname} (@{uname})\n\
         🆔 `{chat_id}`",
        chat_id = c.chat_id
    )
}

/// Poll Telegram forever. For every command: record the user (telling the
/// owner about a brand-new one), ask `handle` for the reply, and send it.
pub async fn run_command_loop<H, Fut>(
    notifier: &TelegramNotifier,
    portfolio: &PgPortfolio,
    mut handle: H,
) -> !
where
    H: FnMut(IncomingCommand) -> Fut,
    Fut: Future<Output = String>,
{
    loop {
        for raw in notifier.poll_commands().await {
            let c = IncomingCommand::from(raw);
            match portfolio
                .upsert_telegram_user(
                    notifier.bot_kind(),
                    &c.chat_id,
                    c.username.as_deref(),
                    c.first_name.as_deref(),
                )
                .await
            {
                Ok(true) => {
                    let _ = notifier.send(&new_user_message(&c)).await;
                }
                Ok(false) => {}
                Err(e) => tracing::warn!(err = format!("{e:#}"), "Failed to upsert telegram user"),
            }

            tracing::info!(
                cmd = c.cmd.as_str(),
                chat_id = c.chat_id,
                "Handling Telegram command"
            );
            let chat_id = c.chat_id.clone();
            let reply = handle(c).await;
            if let Err(e) = notifier.send_to(&chat_id, &reply).await {
                tracing::warn!(
                    err = format!("{e:#}"),
                    chat_id = chat_id,
                    "Failed to reply to command"
                );
            }
        }
        tokio::time::sleep(COMMAND_POLL_INTERVAL).await;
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

    async fn subscribers(&self) -> Vec<(String, Option<String>)> {
        self.portfolio
            .telegram_subscribers(self.notifier.bot_kind())
            .await
            .unwrap_or_default()
    }

    /// Send `message` to the owner and all active subscribers.
    pub async fn broadcast(&self, message: &str) {
        let subs = self.subscribers().await;
        let resp = self.notifier.broadcast(&subs, message).await;
        if !resp.failed.is_empty() {
            // Non-blocking; if the worker is gone the ids are simply
            // re-detected on the next broadcast.
            let _ = self.fail_tx.send(resp.failed);
        }
    }

    /// Send a GIF to the owner and all active subscribers.
    pub async fn broadcast_animation(&self, gif_url: &str) {
        let subs = self.subscribers().await;
        self.notifier.broadcast_animation(&subs, gif_url).await;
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
