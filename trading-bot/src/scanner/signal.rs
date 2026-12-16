//! Trade signals produced by the scanner.

use polymarket_common::signal::SignalSource;

use crate::model::features::MarketFeatures;
use polymarket_common::storage::portfolio::{BetContext, BetSide};
use polymarket_common::storage::postgres::RejectedSignal;

use super::llm::sanitize_markdown;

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
    /// Combined likelihood ratio from all agents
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
    pub fn to_telegram_message(&self) -> String {
        let (emoji, side_label) = match self.side {
            BetSide::Yes => ("\u{1f7e2}", "YES"),
            BetSide::No => ("\u{1f534}", "NO"),
        };

        let source_tag = match self.source {
            SignalSource::XgBoost => "\u{1f916} XGBoost",
            SignalSource::LlmConsensus => "\u{1f9e0} LLM",
            SignalSource::CopyTrade => "\u{1f465} CopyTrade",
        };

        // Format reasoning block based on source
        let reasoning_block =
            if self.source == SignalSource::XgBoost || self.source == SignalSource::CopyTrade {
                format!(
                    "\n\u{1f916} _Model: {:.1}% vs market {:.1}%_",
                    self.estimated_prob * 100.0,
                    self.prior * 100.0
                )
            } else {
                let reasoning_lines: Vec<&str> = self.reasoning.split(" | ").collect();
                if reasoning_lines.len() > 1 {
                    let mut block = String::from("\n\u{1f9e0} *Bayesian Agents:*\n");
                    for line in &reasoning_lines {
                        let safe = sanitize_markdown(line);
                        block.push_str(&format!("  \u{2022} _{safe}_\n"));
                    }
                    block
                } else {
                    format!("\n\u{1f4a1} _{}_", sanitize_markdown(&self.reasoning))
                }
            };

        format!(
            "{emoji} *{side_label} Signal* ({source})\n\n\
             \u{1f4cb} [{question}]({url})\n\n\
             \u{1f4b0} Market price: `{price:.1}\u{00a2}`\n\
             \u{1f9ea} Estimate: `{prior:.1}%` \u{2192} `{posterior:.1}%` (LR=`{lr:.2}`)\n\
             \u{1f4ca} Edge: `+{edge:.1}%`\n\
             \u{1f512} Confidence: `{conf:.0}%`\n\
             \u{1f4d0} Kelly size: `{kelly:.1}%` of bankroll\n\
             \u{1f4a7} Volume: `${vol:.0}`\n\
             \u{1f4f0} News matched: {news_count} articles\n\
             \u{23f0} Expires: {end}\
             {reasoning}",
            source = source_tag,
            question = self.question,
            url = self.polymarket_url,
            price = self.current_price * 100.0,
            prior = self.prior * 100.0,
            posterior = self.estimated_prob * 100.0,
            lr = self.combined_lr,
            edge = self.edge * 100.0,
            conf = self.confidence * 100.0,
            kelly = self.kelly_size * 100.0,
            vol = self.volume,
            news_count = self.news_matched_count,
            end = self.end_date.as_deref().unwrap_or("N/A"),
            reasoning = reasoning_block,
        )
    }

    pub fn score(&self) -> f64 {
        self.edge * self.confidence * self.kelly_size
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

    #[test]
    fn test_signal_score() {
        let signal = Signal {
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
        };
        let expected = 0.20 * 0.80 * 0.10;
        assert!((signal.score() - expected).abs() < 1e-9);
    }
}
