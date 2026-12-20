//! `LiveScanner`: market data, model sidecar, calibration and the `scan` entry point.

use anyhow::Result;
use chrono::Utc;
use reqwest::Client;
use rig::client::{CompletionClient, ProviderClient};
use rig::providers::openai;
use sqlx::PgPool;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use polymarket_common::polymarket::{CLOB_API, GAMMA_API, OrderBook, PolymarketClient};
use tokio::sync::RwLock;

use crate::calibration::CalibrationCurve;
use crate::config::AppConfig;
use crate::model::features::{MarketFeatures, OrderBookStats};
use crate::model::sidecar::SidecarClient;
use crate::rules::{MarketReject, SkipSet, check_market};
use polymarket_common::data::models::{GammaMarket, PriceTick};

use super::news::NewsAggregator;

use super::llm::AgentRole;
use super::signal::ScanResult;

pub struct LiveScanner {
    pub(super) pm: PolymarketClient,
    pub(super) openai_client: openai::Client,
    pub(super) news: NewsAggregator,
    pub(super) pool: PgPool,
    pub(super) calibration: RwLock<CalibrationCurve>,
    pub(super) cfg: Arc<AppConfig>,
    pub(super) sidecar: Option<SidecarClient>,
}

/// Depth, imbalance and spread of an order book. Depth and imbalance are
/// dollar-weighted (price × size); an empty side reads as best bid 0 / best ask 1.
pub(super) fn order_book_stats(book: &OrderBook) -> OrderBookStats {
    let bid_volume: f64 = book.bids.iter().map(|l| l.price * l.size).sum();
    let best_bid = book.bids.iter().map(|l| l.price).fold(0.0_f64, f64::max);
    let ask_volume: f64 = book.asks.iter().map(|l| l.price * l.size).sum();
    let best_ask = book.asks.iter().map(|l| l.price).fold(1.0_f64, f64::min);

    let total_volume = bid_volume + ask_volume;
    let order_imbalance = if total_volume > 0.0 {
        (bid_volume - ask_volume) / total_volume
    } else {
        0.0
    };
    OrderBookStats {
        depth: total_volume,
        order_imbalance,
        spread: (best_ask - best_bid).max(0.0),
    }
}

pub fn parse_days_to_expiry(end_date: &Option<String>) -> f64 {
    end_date
        .as_ref()
        .and_then(|d| chrono::DateTime::parse_from_rfc3339(d).ok())
        .map(|end| {
            let remaining = end.timestamp() - chrono::Utc::now().timestamp();
            (remaining as f64 / 86400.0).max(0.0)
        })
        .unwrap_or(30.0)
}

impl LiveScanner {
    pub async fn new(cfg: &Arc<AppConfig>, pool: PgPool) -> Result<Self> {
        let http = Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .expect("failed to build HTTP client");
        let calibration = CalibrationCurve::load(&pool, cfg.calibration_min_samples).await?;

        // ML model sidecar (full ensemble) — required
        let sidecar = if !cfg.model_sidecar_url.is_empty() {
            let client = SidecarClient::new(&cfg.model_sidecar_url);
            if client.is_healthy().await {
                tracing::info!(url = %cfg.model_sidecar_url, "ML sidecar connected (full ensemble)");
            } else {
                tracing::warn!(url = %cfg.model_sidecar_url, "ML sidecar not healthy yet — predictions will fail until it's ready");
            }
            Some(client)
        } else {
            tracing::warn!("MODEL_SIDECAR_URL not set — model predictions disabled");
            None
        };

        Ok(Self {
            news: NewsAggregator::new(http.clone()),
            pm: PolymarketClient::with_base_urls(http, GAMMA_API, CLOB_API),
            openai_client: openai::Client::from_env()?,
            pool,
            calibration: RwLock::new(calibration),
            cfg: Arc::clone(cfg),
            sidecar,
        })
    }

    /// Reload calibration curve from DB (call periodically).
    pub async fn reload_calibration(&self) -> Result<()> {
        let curve = CalibrationCurve::load(&self.pool, self.cfg.calibration_min_samples).await?;
        *self.calibration.write().await = curve;
        Ok(())
    }

    /// Returns true if the ML sidecar is configured.
    pub fn has_model(&self) -> bool {
        self.sidecar.is_some()
    }

    /// Get model age in seconds from the sidecar health endpoint.
    pub async fn model_age_secs(&self) -> Option<f64> {
        let sidecar = self.sidecar.as_ref()?;
        sidecar.health().await?.model_age_secs
    }

    /// Trigger a warm-start retrain on the sidecar (fire-and-forget).
    /// Logs and swallows errors — warm-start failure must not block normal operation.
    pub async fn trigger_warmstart(&self) {
        let Some(sidecar) = &self.sidecar else { return };
        match sidecar.warmstart().await {
            Ok(()) => tracing::info!("Warm-start retrain triggered"),
            Err(e) => tracing::warn!(err = format!("{e:#}"), "Warm-start retrain request failed"),
        }
    }

    /// Get prediction from the ML sidecar.
    pub(super) async fn predict(
        &self,
        features: &MarketFeatures,
        market_price: f64,
    ) -> Option<(f64, f64)> {
        let sidecar = self.sidecar.as_ref()?;
        match sidecar.predict(features, market_price).await {
            Ok(pred) => {
                tracing::debug!(
                    market_price = format_args!("{:.1}%", market_price * 100.0),
                    ml_prob = format_args!("{:.1}%", pred.prob * 100.0),
                    ml_conf = format_args!("{:.0}%", pred.confidence * 100.0),
                    edge = format_args!("{:+.1}%", (pred.prob - market_price) * 100.0),
                    "Ensemble prediction"
                );
                Some((pred.prob, pred.confidence))
            }
            Err(e) => {
                tracing::warn!(err = format!("{e:#}"), "Sidecar prediction failed");
                None
            }
        }
    }

    /// Batch prediction from the ML sidecar.
    pub(super) async fn predict_batch(
        &self,
        items: &[(MarketFeatures, f64)],
    ) -> Vec<Option<(f64, f64)>> {
        let Some(sidecar) = &self.sidecar else {
            return vec![None; items.len()];
        };
        match sidecar.predict_batch(items).await {
            Ok(preds) => {
                tracing::info!(
                    count = preds.len(),
                    avg_conf = format_args!(
                        "{:.0}%",
                        preds.iter().map(|p| p.confidence).sum::<f64>() / preds.len().max(1) as f64
                            * 100.0
                    ),
                    "Ensemble batch prediction complete"
                );
                preds
                    .into_iter()
                    .map(|p| Some((p.prob, p.confidence)))
                    .collect()
            }
            Err(e) => {
                tracing::warn!(err = format!("{e:#}"), "Sidecar batch prediction failed");
                vec![None; items.len()]
            }
        }
    }

    /// Build an LLM agent for a specific role.
    pub(super) fn build_agent(
        &self,
        role: AgentRole,
    ) -> rig::agent::Agent<openai::responses_api::ResponsesCompletionModel> {
        self.openai_client
            .agent(&self.cfg.llm_model)
            .preamble(role.preamble())
            .temperature(role.temperature())
            .build()
    }

    /// The Polymarket client this scanner reads markets through.
    pub fn polymarket(&self) -> &PolymarketClient {
        &self.pm
    }

    pub(super) async fn fetch_order_book_stats(&self, token_id: &str) -> Result<OrderBookStats> {
        Ok(order_book_stats(&self.pm.order_book(token_id).await?))
    }

    pub(super) async fn fetch_active_markets(&self) -> Result<Vec<GammaMarket>> {
        self.pm.active_markets(self.cfg.max_markets_fetch).await
    }

    pub(super) async fn fetch_price_history(&self, token_id: &str) -> Result<Vec<PriceTick>> {
        // fidelity=60 (60-min ticks) matches training (scripts/fetch_data.py) so
        // volatility/momentum see the same tick spacing at train and serve.
        self.pm.price_history(token_id, Some(60)).await
    }

    /// Log an LLM estimate to the database for calibration tracking.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn log_estimate(
        &self,
        market: &GammaMarket,
        role: &str,
        raw_prob: f64,
        raw_conf: f64,
        consensus_prob: Option<f64>,
        consensus_conf: Option<f64>,
        current_price: f64,
    ) {
        let result = sqlx::query(
            "INSERT INTO llm_estimates \
             (market_id, question, agent_role, raw_probability, raw_confidence, \
              consensus_probability, consensus_confidence, current_price) \
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
        )
        .bind(&market.market_id)
        .bind(&market.question)
        .bind(role)
        .bind(raw_prob)
        .bind(raw_conf)
        .bind(consensus_prob)
        .bind(consensus_conf)
        .bind(current_price)
        .execute(&self.pool)
        .await;

        if let Err(e) = result {
            tracing::warn!(err = format!("{e:#}"), "Failed to log LLM estimate");
        }
    }

    /// Main scan: fetch news → match to markets → LLM assesses impact → signals.
    /// `seen_headlines` tracks already-processed headlines across cycles to avoid
    /// wasting LLM calls on stale news.
    pub async fn scan(
        &self,
        skip: &SkipSet,
        past_bets_summary: &str,
        seen_headlines: &mut std::collections::HashSet<String>,
    ) -> Result<ScanResult> {
        // Step 1: Fetch all active markets
        let markets = self.fetch_active_markets().await?;
        let total = markets.len();
        tracing::info!(total, "Fetched active markets");

        let filter = self.cfg.market_filter();
        let now = Utc::now();
        let mut rejected: HashMap<MarketReject, usize> = HashMap::new();
        let eligible: Vec<GammaMarket> = markets
            .into_iter()
            .filter(|m| match check_market(m, &filter, skip, now) {
                Ok(()) => true,
                Err(r) => {
                    *rejected.entry(r).or_default() += 1;
                    false
                }
            })
            .collect();

        // Survivors after each stage, in check order (same breakdown as before).
        let mut left = total;
        let mut after = |rs: &[MarketReject]| {
            left -= rs
                .iter()
                .map(|r| rejected.get(r).copied().unwrap_or(0))
                .sum::<usize>();
            left
        };
        let n_binary = after(&[MarketReject::NotBinary]);
        let n_volume = after(&[MarketReject::LowVolume]);
        let n_expiry = after(&[MarketReject::NoYesToken, MarketReject::OutsideExpiryWindow]);
        let n_skip = after(&[MarketReject::Skipped]);
        let n_event = after(&[MarketReject::EventHeld]);
        let n_sports = after(&[MarketReject::Sports]);

        tracing::info!(
            total,
            binary = n_binary,
            volume = n_volume,
            expiry = n_expiry,
            skip_ids = n_skip,
            event_slug = n_event,
            sports_filtered = n_sports,
            eligible = eligible.len(),
            "Market filter breakdown (vol>${}, ≤{}d expiry, block_sports={})",
            self.cfg.min_volume,
            self.cfg.max_days_to_expiry,
            self.cfg.block_sports,
        );

        let markets_scanned = eligible.len();

        if eligible.is_empty() {
            tracing::info!("No eligible markets, skipping scan");
            return Ok(ScanResult {
                signals: vec![],
                rejections: vec![],
                markets_scanned: 0,
                news_total: 0,
                news_new: 0,
                news_matched: 0,
                llm_assessed: 0,
                source_counts: vec![],
            });
        }

        // If we have a model, use MODEL-FIRST funnel.
        // Otherwise fall back to NEWS-FIRST funnel (LLM).
        if self.has_model() {
            self.scan_model_first(&eligible, seen_headlines, markets_scanned)
                .await
        } else {
            self.scan_news_first(
                &eligible,
                past_bets_summary,
                seen_headlines,
                markets_scanned,
            )
            .await
        }
    }

    /// Get YES token IDs for all eligible markets (for websocket subscription).
    pub async fn eligible_token_ids(&self) -> Result<Vec<(String, String)>> {
        let markets = self.fetch_active_markets().await?;
        let filter = self.cfg.market_filter();
        let none = SkipSet::default();
        let now = Utc::now();
        let pairs: Vec<(String, String)> = markets
            .into_iter()
            .filter(|m| check_market(m, &filter, &none, now).is_ok())
            .filter_map(|m| {
                let token = m.yes_token_id()?;
                Some((token, m.market_id.clone()))
            })
            .collect();
        Ok(pairs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_book_stats_weights_by_dollars() {
        use polymarket_common::polymarket::BookLevel;
        let book = OrderBook {
            bids: vec![
                BookLevel {
                    price: 0.4,
                    size: 10.0,
                },
                BookLevel {
                    price: 0.3,
                    size: 10.0,
                },
            ],
            asks: vec![BookLevel {
                price: 0.6,
                size: 5.0,
            }],
        };
        let st = order_book_stats(&book);
        assert!((st.depth - 10.0).abs() < 1e-9);
        assert!((st.order_imbalance - 0.4).abs() < 1e-9);
        assert!((st.spread - 0.2).abs() < 1e-9);
    }

    #[test]
    fn order_book_stats_empty_book() {
        let st = order_book_stats(&OrderBook::default());
        assert_eq!(st.depth, 0.0);
        assert_eq!(st.order_imbalance, 0.0);
        assert_eq!(st.spread, 1.0);
    }
}
