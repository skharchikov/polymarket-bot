//! WebSocket alert assessment: one market, same filter and gate as the scan.

use anyhow::Result;
use chrono::Utc;

use polymarket_common::signal::SignalSource;

use crate::bayesian::{self, BayesianEstimate};
use crate::model::features::MarketFeatures;
use crate::rules::{GateInput, SkipSet, check_market, gate};
use polymarket_common::storage::portfolio::{BetContext, BetSide};

use super::live::{LiveScanner, parse_days_to_expiry};
use super::signal::Signal;

impl LiveScanner {
    /// Quickly assess a single market triggered by a websocket price move.
    /// Uses ML model (sidecar or local XGBoost fallback).
    pub async fn assess_alert(
        &self,
        market_id: &str,
        ws_price: f64,
        skip: &SkipSet,
    ) -> Result<Option<Signal>> {
        if !self.has_model() {
            return Ok(None);
        }

        // Fetch fresh market data (query endpoint includes events for event_slug)
        let market = self.pm.market_with_events(market_id).await?;

        // Same market rules as the scan (ADR 009 sports block, skip lists, ...).
        if let Err(r) = check_market(&market, &self.cfg.market_filter(), skip, Utc::now()) {
            tracing::debug!(market_id, reason = ?r, "WS alert — market filtered");
            return Ok(None);
        }

        let current_price = market.yes_price().unwrap_or(ws_price);
        let token_id = match market.yes_token_id() {
            Some(t) => t,
            None => return Ok(None),
        };

        let history = self
            .fetch_price_history(&token_id)
            .await
            .unwrap_or_default();

        let features = MarketFeatures::from_market_and_history(&market, current_price, &history);
        let (ml_prob, ml_conf) = match self.predict(&features, current_price).await {
            Some(p) => p,
            None => return Ok(None),
        };

        let lr = if current_price > 0.01 && current_price < 0.99 {
            (ml_prob / current_price) / ((1.0 - ml_prob) / (1.0 - current_price))
        } else {
            1.0
        };

        let estimate = BayesianEstimate {
            posterior: ml_prob,
            combined_lr: 0.0,
            confidence: ml_conf,
            reasoning: String::new(),
        };

        let (side, edge, bet_price, bet_prob) =
            match bayesian::compute_edge(&estimate, current_price) {
                Some((true, edge, price, prob)) => (BetSide::Yes, edge, price, prob),
                Some((false, edge, price, prob)) => (BetSide::No, edge, price, prob),
                None => return Ok(None),
            };

        let gate_input = GateInput {
            side,
            edge,
            bet_price,
            bet_prob,
            confidence: ml_conf,
        };
        let kelly_size = match gate(&gate_input, &self.cfg.ws_gate()) {
            Ok(g) => g.kelly_size,
            Err(r) => {
                tracing::debug!(market_id, reason = %r.reason, "WS alert — gate rejected");
                return Ok(None);
            }
        };

        let reasoning = format!(
            "ML (WS trigger): {:.1}% (market {:.1}%)",
            ml_prob * 100.0,
            current_price * 100.0
        );

        Ok(Some(Signal {
            market_id: market.market_id.clone(),
            question: market.question.clone(),
            side,
            current_price: bet_price,
            estimated_prob: bet_prob,
            confidence: ml_conf,
            edge,
            kelly_size,
            reasoning,
            end_date: market.end_date.clone(),
            volume: market.volume_num,
            polymarket_url: market.polymarket_url(),
            prior: current_price,
            combined_lr: lr,
            news_matched_count: 0,
            source: SignalSource::XgBoost,
            days_to_expiry: parse_days_to_expiry(&market.end_date),
            event_slug: market.event_slug().map(String::from),
            context: BetContext {
                btc_price: 0.0,
                eth_price: 0.0,
                sol_price: 0.0,
                btc_24h_change: 0.0,
                btc_funding_rate: 0.0,
                btc_open_interest: 0.0,
                fear_greed: String::new(),
                book_depth: 0.0,
                news_headlines: Vec::new(),
                signal: None,
            },
            features: Some(features),
        }))
    }
}
