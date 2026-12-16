//! Prediction log, LLM estimates, Brier score and rejected/blocked signals.

use anyhow::Result;

use super::portfolio::BetSide;
use super::postgres::{PgPortfolio, RejectedSignal};

impl PgPortfolio {
    /// Resolve LLM estimates when a market resolves (for calibration tracking).
    pub async fn resolve_estimates(&self, market_id: &str, yes_won: bool) -> Result<()> {
        sqlx::query(
            "UPDATE llm_estimates SET resolved = true, outcome = $1, resolved_at = NOW() \
             WHERE market_id = $2 AND resolved = false",
        )
        .bind(yes_won)
        .bind(market_id)
        .execute(&self.pool)
        .await?;
        // Also resolve prediction_log entries
        sqlx::query(
            "UPDATE prediction_log SET resolved = true, outcome = $1, resolved_at = NOW() \
             WHERE market_id = $2 AND resolved = false",
        )
        .bind(yes_won)
        .bind(market_id)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    /// Log a model prediction for Brier score tracking.
    #[allow(clippy::too_many_arguments)]
    pub async fn log_prediction(
        &self,
        market_id: &str,
        source: &str,
        market_price: f64,
        model_prob: f64,
        posterior: f64,
        confidence: f64,
        edge: f64,
    ) -> Result<()> {
        sqlx::query(
            "INSERT INTO prediction_log (market_id, source, market_price, model_prob, posterior, confidence, edge) \
             VALUES ($1,$2,$3,$4,$5,$6,$7)",
        )
        .bind(market_id)
        .bind(source)
        .bind(market_price)
        .bind(model_prob)
        .bind(posterior)
        .bind(confidence)
        .bind(edge)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    /// Compute Brier score from resolved predictions.
    /// Returns (brier_score, n_predictions, market_brier) or None if no data.
    pub async fn brier_score(&self) -> Result<Option<(f64, usize, f64)>> {
        #[derive(sqlx::FromRow)]
        struct PredRow {
            posterior: f64,
            market_price: f64,
            outcome: Option<bool>,
        }

        let rows: Vec<PredRow> = sqlx::query_as(
            "SELECT posterior, market_price, outcome FROM prediction_log \
             WHERE resolved = true AND outcome IS NOT NULL AND source != 'copy_trade'",
        )
        .fetch_all(&self.pool)
        .await?;

        if rows.is_empty() {
            return Ok(None);
        }

        let n = rows.len();
        let mut model_sum = 0.0;
        let mut market_sum = 0.0;

        for r in &rows {
            let actual = if r.outcome.unwrap_or(false) { 1.0 } else { 0.0 };
            model_sum += (r.posterior - actual).powi(2);
            market_sum += (r.market_price - actual).powi(2);
        }

        Ok(Some((model_sum / n as f64, n, market_sum / n as f64)))
    }

    /// Market IDs rejected in the last `hours` — skip re-assessment.
    pub async fn recently_rejected_market_ids(&self, hours: i32) -> Result<Vec<String>> {
        let rows: Vec<(String,)> = sqlx::query_as(
            "SELECT DISTINCT market_id FROM rejected_signals \
             WHERE created_at > NOW() - make_interval(hours => $1)",
        )
        .bind(hours)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(|r| r.0).collect())
    }

    /// Persist a correlation-blocked signal so future checks treat it like an open bet.
    pub async fn save_correlation_blocked(
        &self,
        market_id: &str,
        question: &str,
        side: &BetSide,
        reason: &str,
        end_date: Option<&str>,
    ) -> Result<()> {
        sqlx::query(
            "INSERT INTO correlation_blocked (market_id, question, side, reason, end_date) \
             VALUES ($1, $2, $3, $4, $5)",
        )
        .bind(market_id)
        .bind(question)
        .bind(match side {
            BetSide::Yes => "Yes",
            BetSide::No => "No",
        })
        .bind(reason)
        .bind(end_date)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    /// Fetch recent correlation-blocked signals that are still relevant:
    /// - has an end_date in the future, OR
    /// - no end_date but was blocked within the last 7 days.
    pub async fn recent_correlation_blocked(&self) -> Result<Vec<(String, BetSide)>> {
        let rows: Vec<(String, String)> = sqlx::query_as(
            "SELECT question, side FROM correlation_blocked \
             WHERE (end_date IS NOT NULL AND end_date::timestamptz > NOW()) \
                OR (end_date IS NULL AND created_at > NOW() - INTERVAL '7 days')",
        )
        .fetch_all(&self.pool)
        .await?;
        Ok(rows
            .into_iter()
            .map(|(q, s)| {
                let side = if s == "No" { BetSide::No } else { BetSide::Yes };
                (q, side)
            })
            .collect())
    }

    /// Persist rejected signals for post-hoc analysis.
    pub async fn save_rejected_signals(&self, rejections: &[RejectedSignal]) -> Result<()> {
        for r in rejections {
            sqlx::query(
                "INSERT INTO rejected_signals \
                 (market_id, question, reason, current_price, estimated_prob, edge, confidence, combined_lr) \
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
            )
            .bind(&r.market_id)
            .bind(&r.question)
            .bind(&r.reason)
            .bind(r.current_price)
            .bind(r.estimated_prob)
            .bind(r.edge)
            .bind(r.confidence)
            .bind(r.combined_lr)
            .execute(&self.pool)
            .await?;
        }
        Ok(())
    }
}
