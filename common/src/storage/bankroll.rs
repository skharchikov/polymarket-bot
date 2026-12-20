//! Global and per-strategy bankrolls, daily signal counters and report flags.

use anyhow::Result;
use chrono::Utc;

use super::postgres::PgPortfolio;

impl PgPortfolio {
    pub async fn starting_bankroll(&self) -> Result<f64> {
        self.get_f64("starting_bankroll").await
    }

    pub async fn bankroll(&self) -> Result<f64> {
        self.get_f64("bankroll").await
    }

    /// Get bankroll for a specific strategy.
    pub async fn strategy_bankroll(&self, strategy: &str) -> Result<f64> {
        self.get_f64(&format!("bankroll:{strategy}")).await
    }

    /// Get the starting (initial) bankroll for a specific strategy.
    pub async fn strategy_starting_bankroll(&self, strategy: &str) -> Result<f64> {
        self.get_f64(&format!("starting_bankroll:{strategy}")).await
    }

    /// Initialize per-strategy bankroll keys if they don't exist.
    /// Each strategy gets `strategy_bankroll` EUR independently.
    /// `strategy_names` is a slice of strategy name strings (e.g. "aggressive").
    pub async fn init_strategy_bankrolls(
        &self,
        strategy_names: &[String],
        strategy_bankroll: f64,
    ) -> Result<()> {
        for name in strategy_names {
            let key = format!("bankroll:{name}");
            if !self.key_exists(&key).await? {
                self.upsert_f64(&key, strategy_bankroll).await?;
                tracing::info!(
                    strategy = %name,
                    bankroll = format_args!("€{strategy_bankroll:.2}"),
                    "Initialized strategy bankroll"
                );
            }
            let start_key = format!("starting_bankroll:{name}");
            if !self.key_exists(&start_key).await? {
                self.upsert_f64(&start_key, strategy_bankroll).await?;
            }
        }

        // Store active strategy names so /stats can show all of them
        let strat_names: Vec<&str> = strategy_names.iter().map(|s| s.as_str()).collect();
        self.upsert_text("active_strategies", &strat_names.join(","))
            .await?;

        // Set starting_bankroll only if not already stored (first run)
        if !self.key_exists("starting_bankroll").await? || self.starting_bankroll().await? == 0.0 {
            let total = strategy_names.len() as f64 * strategy_bankroll;
            self.upsert_f64("starting_bankroll", total).await?;
            tracing::info!(
                starting = format_args!("€{total:.2}"),
                "Set starting_bankroll (first run)"
            );
        }

        // Init signal counters (idempotent — won't overwrite existing)
        for name in strategy_names {
            let key = format!("signals_sent_today:{name}");
            if !self.key_exists(&key).await? {
                self.upsert_f64(&key, 0.0).await?;
            }
            let key = format!("last_signal_date:{name}");
            if !self.key_exists(&key).await? {
                self.upsert_text(&key, "").await?;
            }
        }

        Ok(())
    }

    pub async fn signals_sent_today(&self) -> Result<usize> {
        Ok(self.get_f64("signals_sent_today").await? as usize)
    }

    pub async fn strategy_signals_today(&self, strategy: &str) -> Result<usize> {
        Ok(self
            .get_f64(&format!("signals_sent_today:{strategy}"))
            .await? as usize)
    }

    pub async fn reset_daily_if_needed(&self) -> Result<()> {
        let today = Utc::now().format("%Y-%m-%d").to_string();
        let last = self.get_text("last_signal_date").await?;
        if last != today {
            self.set_f64("signals_sent_today", 0.0).await?;
            self.set_text("last_signal_date", &today).await?;
        }
        Ok(())
    }

    pub async fn reset_strategy_daily_if_needed(&self, strategy: &str) -> Result<()> {
        let today = Utc::now().format("%Y-%m-%d").to_string();
        let last = self
            .get_text(&format!("last_signal_date:{strategy}"))
            .await?;
        if last != today {
            self.set_f64(&format!("signals_sent_today:{strategy}"), 0.0)
                .await?;
            self.set_text(&format!("last_signal_date:{strategy}"), &today)
                .await?;
        }
        Ok(())
    }

    pub async fn should_send_daily_report(&self) -> Result<bool> {
        let today = Utc::now().format("%Y-%m-%d").to_string();
        let last = self.get_text("last_daily_report_date").await?;
        Ok(last != today)
    }

    pub async fn mark_daily_report_sent(&self) -> Result<()> {
        let today = Utc::now().format("%Y-%m-%d").to_string();
        self.set_text("last_daily_report_date", &today).await
    }
}
