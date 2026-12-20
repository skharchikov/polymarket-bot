use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use sqlx::PgPool;

use super::portfolio::BetSide;

/// A signal that was evaluated but didn't pass the scanner gate.
#[derive(Debug, Clone)]
pub struct RejectedSignal {
    pub market_id: String,
    pub question: String,
    pub reason: String,
    pub current_price: Option<f64>,
    pub estimated_prob: Option<f64>,
    pub edge: Option<f64>,
    pub confidence: Option<f64>,
    pub combined_lr: Option<f64>,
}

/// Returned from resolve_bet with all context needed for a rich Telegram message.
#[allow(dead_code)]
pub struct ResolvedBet {
    pub bet_id: i32,
    pub question: String,
    pub side: BetSide,
    pub won: bool,
    pub entry_price: f64,
    pub cost: f64,
    pub entry_fee: f64,
    pub shares: f64,
    pub edge: f64,
    pub confidence: f64,
    pub pnl: f64,
    pub bankroll: f64,
    pub total_wins: usize,
    pub total_losses: usize,
    pub total_pnl: f64,
    pub strat_wins: usize,
    pub strat_losses: usize,
    pub strat_pnl: f64,
    pub strategy: String,
    pub source: String,
    pub market_id: String,
}

/// Postgres-backed portfolio state.
pub struct PgPortfolio {
    pub(super) pool: PgPool,
}

impl PgPortfolio {
    pub async fn new(pool: PgPool) -> Result<Self> {
        Ok(Self { pool })
    }

    pub async fn run_migrations(&self) -> Result<()> {
        sqlx::migrate!("../migrations")
            .run(&self.pool)
            .await
            .context("failed to run migrations")?;
        Ok(())
    }
}

// --- Copy trading structs ---
// Not yet called from main — will be integrated in a later phase.

/// A trader we are following for copy-trade signals.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct FollowedTrader {
    pub id: i32,
    pub proxy_wallet: String,
    pub username: Option<String>,
    pub source: String,
    pub rank: Option<i32>,
    pub pnl: Option<f64>,
    pub pnl_month: Option<f64>,
    pub volume: Option<f64>,
    pub win_rate: Option<f64>,
    pub added_at: DateTime<Utc>,
    pub last_checked_at: Option<DateTime<Utc>>,
    pub active: bool,
}

/// An event row already persisted to `copy_trade_events`.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct CopyTradeEvent {
    pub id: i32,
    pub trader_wallet: String,
    pub market_id: String,
    pub condition_id: String,
    pub side: String,
    pub price: f64,
    pub size_usd: f64,
    pub tx_hash: Option<String>,
    pub detected_at: DateTime<Utc>,
    pub acted_on: bool,
    pub skip_reason: Option<String>,
}

/// Data needed to insert a new copy-trade event.
#[derive(Debug, Clone)]
pub struct NewCopyTradeEvent {
    pub trader_wallet: String,
    pub market_id: String,
    pub condition_id: String,
    pub side: String,
    pub price: f64,
    pub size_usd: f64,
    pub tx_hash: Option<String>,
}

// --- Copy trading DB row type ---

#[derive(sqlx::FromRow)]
pub(super) struct FollowedTraderRow {
    id: i32,
    proxy_wallet: String,
    username: Option<String>,
    source: String,
    rank: Option<i32>,
    pnl: Option<f64>,
    pnl_month: Option<f64>,
    volume: Option<f64>,
    win_rate: Option<f64>,
    added_at: DateTime<Utc>,
    last_checked_at: Option<DateTime<Utc>>,
    active: bool,
}

impl FollowedTraderRow {
    pub(super) fn into_trader(self) -> FollowedTrader {
        FollowedTrader {
            id: self.id,
            proxy_wallet: self.proxy_wallet,
            username: self.username.and_then(crate::format::chosen_name),
            source: self.source,
            rank: self.rank,
            pnl: self.pnl,
            pnl_month: self.pnl_month,
            volume: self.volume,
            win_rate: self.win_rate,
            added_at: self.added_at,
            last_checked_at: self.last_checked_at,
            active: self.active,
        }
    }
}
