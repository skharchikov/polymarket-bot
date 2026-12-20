//! Trade signals produced by the scanner.

use polymarket_common::signal::SignalSource;

use crate::model::features::MarketFeatures;
use polymarket_common::storage::portfolio::{BetContext, BetSide, SignalMeta};
use polymarket_common::storage::postgres::RejectedSignal;

#[derive(Debug, Clone)]
pub struct Signal {
    pub market_id: String,
    pub question: String,
    pub side: BetSide,
    pub current_price: f64,
    pub estimated_prob: f64,
    pub confidence: f64,
    pub edge: f64,
    pub kelly_size: f64,
    pub reasoning: String,
    pub end_date: Option<String>,
    pub volume: f64,
    pub polymarket_url: String,
    /// Bayesian prior (market price) before update
    pub prior: f64,
    /// Likelihood ratio for YES, combined from all agents
    pub combined_lr: f64,
    /// Number of news items matched to this market
    pub news_matched_count: usize,
    pub context: BetContext,
    /// Whether this signal came from XGBoost or LLM
    pub source: SignalSource,
    /// Days until market expiry (for terminal risk scaling)
    pub days_to_expiry: f64,
    /// Event slug grouping related markets (e.g. multi-outcome events)
    pub event_slug: Option<String>,
    /// Exact feature vector at signal time for online learning (ADR 004).
    pub features: Option<MarketFeatures>,
}

impl Signal {
    pub fn score(&self) -> f64 {
        self.edge * self.confidence * self.kelly_size
    }

    /// The bet context to store, with the details the bet card shows.
    pub fn bet_context(&self, correlation: &str, price_move: bool) -> BetContext {
        let likelihood_ratio = match self.side {
            BetSide::No if self.combined_lr > 0.0 => 1.0 / self.combined_lr,
            _ => self.combined_lr,
        };
        BetContext {
            signal: Some(SignalMeta {
                volume: self.volume,
                likelihood_ratio,
                news_count: self.news_matched_count,
                correlation: correlation.to_string(),
                price_move,
            }),
            ..self.context.clone()
        }
    }
}

pub struct ScanResult {
    pub signals: Vec<Signal>,
    pub rejections: Vec<RejectedSignal>,
    pub markets_scanned: usize,
    pub news_total: usize,
    pub news_new: usize,
    pub news_matched: usize,
    pub llm_assessed: usize,
    /// Per-source news counts: (source_name, count)
    pub source_counts: Vec<(String, usize)>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_signal() -> Signal {
        Signal {
            market_id: "test".into(),
            question: "Test?".into(),
            side: BetSide::Yes,
            current_price: 0.50,
            estimated_prob: 0.70,
            confidence: 0.80,
            edge: 0.20,
            kelly_size: 0.10,
            reasoning: "test".into(),
            end_date: None,
            volume: 1000.0,
            polymarket_url: String::new(),
            prior: 0.50,
            combined_lr: 2.33,
            news_matched_count: 3,
            source: SignalSource::LlmConsensus,
            days_to_expiry: 7.0,
            event_slug: None,
            context: BetContext::default(),
            features: None,
        }
    }

    #[test]
    fn bet_context_states_the_likelihood_ratio_for_our_side() {
        let mut signal = sample_signal();
        signal.combined_lr = 0.5;
        let meta = |s: &Signal| s.bet_context("no overlap", true).signal.unwrap();
        assert_eq!(meta(&signal).likelihood_ratio, 0.5);
        signal.side = BetSide::No;
        let m = meta(&signal);
        assert_eq!(m.likelihood_ratio, 2.0);
        assert_eq!((m.volume, m.news_count), (1000.0, 3));
        assert_eq!(m.correlation, "no overlap");
        assert!(m.price_move);
    }

    #[test]
    fn test_signal_score() {
        let signal = sample_signal();
        let expected = 0.20 * 0.80 * 0.10;
        assert!((signal.score() - expected).abs() < 1e-9);
    }
}
