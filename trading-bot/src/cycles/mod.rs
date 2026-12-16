mod alerts;
mod bet_scan;
mod housekeeping;

pub use alerts::alert_loop;
pub use bet_scan::bet_scan_cycle;
pub use housekeeping::housekeeping_cycle;

use crate::rules::SkipSet;
use crate::scanner::correlation::CorrelationDecision;
use crate::scanner::live::LiveScanner;
use polymarket_common::storage::portfolio::BetSide;
use polymarket_common::storage::postgres::PgPortfolio;

/// Skip set for the scheduled scan: open, recently rejected (6h) and resolved
/// markets, plus events with an open ML bet (copy bets don't block ML).
/// Skip set for WebSocket alerts: resolved markets and events with an open ML
/// bet. Deliberately excludes recent rejections — a price move is new information.
pub(super) async fn ws_skip_set(portfolio: &PgPortfolio) -> anyhow::Result<SkipSet> {
    Ok(SkipSet {
        market_ids: portfolio
            .resolved_bet_market_ids()
            .await?
            .into_iter()
            .collect(),
        event_slugs: portfolio
            .open_ml_bet_event_slugs()
            .await?
            .into_iter()
            .collect(),
    })
}

pub(super) async fn scan_skip_set(portfolio: &PgPortfolio) -> anyhow::Result<SkipSet> {
    let mut market_ids: std::collections::HashSet<String> =
        portfolio.open_bet_market_ids().await?.into_iter().collect();
    market_ids.extend(portfolio.recently_rejected_market_ids(6).await?);
    market_ids.extend(portfolio.resolved_bet_market_ids().await?);
    let event_slugs = portfolio
        .open_ml_bet_event_slugs()
        .await?
        .into_iter()
        .collect();
    Ok(SkipSet {
        market_ids,
        event_slugs,
    })
}

/// Runs the LLM portfolio correlation check for a slice of candidates against
/// currently open bets and recently blocked signals. Returns one decision per
/// candidate, defaulting to `keep = true` on any error or when there is nothing
/// to correlate against.
pub(super) async fn portfolio_correlation_check(
    scanner: &LiveScanner,
    portfolio: &PgPortfolio,
    candidates: &[(String, String, BetSide)],
) -> Vec<CorrelationDecision> {
    let open_bets = portfolio.open_ml_bets().await.unwrap_or_default();
    let blocked = portfolio
        .recent_correlation_blocked()
        .await
        .unwrap_or_default();
    if candidates.is_empty() || (open_bets.is_empty() && blocked.is_empty()) {
        return candidates
            .iter()
            .map(|_| CorrelationDecision {
                keep: true,
                reason: "No open bets to correlate against".to_string(),
            })
            .collect();
    }
    tracing::info!(
        candidates = candidates.len(),
        open_bets = open_bets.len(),
        blocked = blocked.len(),
        "Running portfolio correlation check"
    );
    scanner
        .check_portfolio_correlation(candidates, &open_bets, &blocked)
        .await
        .unwrap_or_else(|e| {
            tracing::warn!(
                err = format!("{e:#}"),
                "Correlation check failed, keeping all candidates"
            );
            candidates
                .iter()
                .map(|_| CorrelationDecision {
                    keep: true,
                    reason: "Check failed — defaulting to keep".to_string(),
                })
                .collect()
        })
}
