//! Shared application state for the copy-trading bot.
//!
//! Bundles the cross-cutting dependencies (DB, notifier, HTTP client, config,
//! trader monitor) plus the broadcaster, so cycles/loops take a single
//! `&AppState` instead of a growing list of individual params. Built once in
//! `run_live`, wrapped in `Arc`, and cloned into each spawned loop.

use std::sync::Arc;

use crate::config::CopyTradingConfig;
use crate::scanner::copy_trader::CopyTraderMonitor;
use crate::telegram::notifier::TelegramNotifier;
use polymarket_common::polymarket::PolymarketClient;
use polymarket_common::runtime::Broadcaster;
use polymarket_common::storage::postgres::PgPortfolio;

pub struct AppState {
    pub portfolio: Arc<PgPortfolio>,
    pub notifier: Arc<TelegramNotifier>,
    pub monitor: Arc<CopyTraderMonitor>,
    pub cfg: Arc<CopyTradingConfig>,
    pub http: reqwest::Client,
    /// Gamma/CLOB market lookups (shares `http`).
    pub pm: PolymarketClient,
    /// Sends to owner + subscribers; prunes unreachable chats in the background.
    pub broadcaster: Broadcaster,
}
