//! Key-value store over the `portfolio` table (bankrolls, counters, flags).

use anyhow::Result;

use super::postgres::PgPortfolio;

impl PgPortfolio {
    pub(super) async fn get_f64(&self, key: &str) -> Result<f64> {
        let row: Option<(Option<f64>,)> =
            sqlx::query_as("SELECT value_f64 FROM portfolio WHERE key = $1")
                .bind(key)
                .fetch_optional(&self.pool)
                .await?;
        Ok(row.and_then(|r| r.0).unwrap_or(0.0))
    }

    pub(super) async fn set_f64(&self, key: &str, val: f64) -> Result<()> {
        sqlx::query("UPDATE portfolio SET value_f64 = $1 WHERE key = $2")
            .bind(val)
            .bind(key)
            .execute(&self.pool)
            .await?;
        Ok(())
    }

    pub(super) async fn get_text(&self, key: &str) -> Result<String> {
        let row: Option<(Option<String>,)> =
            sqlx::query_as("SELECT value_text FROM portfolio WHERE key = $1")
                .bind(key)
                .fetch_optional(&self.pool)
                .await?;
        Ok(row.and_then(|r| r.0).unwrap_or_default())
    }

    pub(super) async fn set_text(&self, key: &str, val: &str) -> Result<()> {
        sqlx::query("UPDATE portfolio SET value_text = $1 WHERE key = $2")
            .bind(val)
            .bind(key)
            .execute(&self.pool)
            .await?;
        Ok(())
    }

    pub async fn upsert_f64_pub(&self, key: &str, val: f64) -> Result<()> {
        self.upsert_f64(key, val).await
    }

    /// Read a text metadata value from the `portfolio` kv table (empty string if absent).
    pub async fn get_text_pub(&self, key: &str) -> Result<String> {
        self.get_text(key).await
    }

    /// Insert-or-update a text metadata value in the `portfolio` kv table.
    pub async fn upsert_text_pub(&self, key: &str, val: &str) -> Result<()> {
        self.upsert_text(key, val).await
    }

    /// Whether new entries are paused for a strategy (kv `paused:<strategy>` == "1").
    pub async fn is_strategy_paused(&self, strategy: &str) -> Result<bool> {
        Ok(self.get_text(&format!("paused:{strategy}")).await? == "1")
    }

    /// Pause or resume new entries for a strategy.
    pub async fn set_strategy_paused(&self, strategy: &str, paused: bool) -> Result<()> {
        self.upsert_text(&format!("paused:{strategy}"), if paused { "1" } else { "" })
            .await
    }

    pub(super) async fn upsert_f64(&self, key: &str, val: f64) -> Result<()> {
        sqlx::query(
            "INSERT INTO portfolio (key, value_f64) VALUES ($1, $2) \
             ON CONFLICT (key) DO UPDATE SET value_f64 = EXCLUDED.value_f64",
        )
        .bind(key)
        .bind(val)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    pub(super) async fn upsert_text(&self, key: &str, val: &str) -> Result<()> {
        sqlx::query(
            "INSERT INTO portfolio (key, value_text) VALUES ($1, $2) \
             ON CONFLICT (key) DO UPDATE SET value_text = EXCLUDED.value_text",
        )
        .bind(key)
        .bind(val)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    // --- public API matching PortfolioState ---

    /// Ensure a portfolio key exists with a default value; no-op if it already exists.
    pub async fn ensure_key(&self, key: &str, default: f64) -> Result<()> {
        sqlx::query(
            "INSERT INTO portfolio (key, value_f64) VALUES ($1, $2) ON CONFLICT (key) DO NOTHING",
        )
        .bind(key)
        .bind(default)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    /// Check if a portfolio key exists.
    pub(super) async fn key_exists(&self, key: &str) -> Result<bool> {
        let row: Option<(i32,)> = sqlx::query_as("SELECT 1 FROM portfolio WHERE key = $1")
            .bind(key)
            .fetch_optional(&self.pool)
            .await?;
        Ok(row.is_some())
    }
}
