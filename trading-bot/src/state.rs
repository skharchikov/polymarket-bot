//! Shared application state for the trading bot.
//!
//! Built once in `run_live`, wrapped in `Arc`, and handed to every loop,
//! cycle and command so none of them takes a growing list of parameters.

use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::time::Instant;

use crate::config::AppConfig;
use crate::scanner::live::LiveScanner;
use crate::strategy::StrategyProfile;
use crate::telegram::notifier::TelegramNotifier;
use polymarket_common::polymarket::PolymarketClient;
use polymarket_common::runtime::Broadcaster;
use polymarket_common::storage::postgres::PgPortfolio;

/// Counters shown by `/health`.
#[derive(Default)]
pub struct ScanStats {
    pub scans_completed: AtomicU64,
    pub markets_scanned: AtomicU64,
    pub news_total: AtomicU64,
    pub news_new: AtomicU64,
    pub signals_found: AtomicU64,
}

pub struct AppState {
    pub cfg: Arc<AppConfig>,
    pub portfolio: Arc<PgPortfolio>,
    /// Owner-only sends and direct replies.
    pub notifier: Arc<TelegramNotifier>,
    /// Owner + subscribers; prunes unreachable chats in the background.
    pub broadcaster: Broadcaster,
    pub scanner: LiveScanner,
    pub strategies: Vec<StrategyProfile>,
    pub stats: ScanStats,
    /// Short-timeout client for interactive lookups (commands): a slow
    /// Gamma must not stall a Telegram reply.
    pub quick_pm: PolymarketClient,
    pub started: Instant,
}
