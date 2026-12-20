//! Telegram users and subscribers, per bot.

use anyhow::Result;
use chrono::{DateTime, Utc};

use super::postgres::PgPortfolio;

impl PgPortfolio {
    /// Upsert a Telegram user for a specific bot. Returns `true` if a new row
    /// was inserted (first time this user joined this bot).
    pub async fn upsert_telegram_user(
        &self,
        bot: &str,
        chat_id: &str,
        username: Option<&str>,
        first_name: Option<&str>,
    ) -> Result<bool> {
        // `xmax = 0` is true only for a freshly INSERTed row (no prior version),
        // false when the ON CONFLICT UPDATE branch ran.
        // `active = TRUE` in the UPDATE branch auto-reactivates a returning user
        // who had previously been pruned.
        let row: (bool,) = sqlx::query_as(
            "INSERT INTO telegram_users (bot, chat_id, username, first_name, last_seen) \
             VALUES ($1, $2, $3, $4, NOW()) \
             ON CONFLICT (bot, chat_id) DO UPDATE SET \
               username = COALESCE(EXCLUDED.username, telegram_users.username), \
               first_name = COALESCE(EXCLUDED.first_name, telegram_users.first_name), \
               active = TRUE, \
               last_seen = NOW() \
             RETURNING (xmax = 0) AS inserted",
        )
        .bind(bot)
        .bind(chat_id)
        .bind(username)
        .bind(first_name)
        .fetch_one(&self.pool)
        .await?;
        Ok(row.0)
    }

    /// Full subscriber detail for the owner's `/subscribers` view (this bot only),
    /// active first then most-recently-seen.
    pub async fn list_subscribers(&self, bot: &str) -> Result<Vec<crate::format::SubscriberRow>> {
        #[derive(sqlx::FromRow)]
        struct Row {
            chat_id: String,
            username: Option<String>,
            first_name: Option<String>,
            active: bool,
            last_seen: DateTime<Utc>,
        }
        let rows: Vec<Row> = sqlx::query_as(
            "SELECT chat_id, username, first_name, active, last_seen \
             FROM telegram_users WHERE bot = $1 \
             ORDER BY active DESC, last_seen DESC",
        )
        .bind(bot)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows
            .into_iter()
            .map(|r| crate::format::SubscriberRow {
                chat_id: r.chat_id,
                username: r.username,
                first_name: r.first_name,
                active: r.active,
                last_seen: r.last_seen,
            })
            .collect())
    }

    /// Active subscriber chat IDs (with usernames for logging) for a specific bot.
    pub async fn telegram_subscribers(&self, bot: &str) -> Result<Vec<(String, Option<String>)>> {
        let rows: Vec<(String, Option<String>)> = sqlx::query_as(
            "SELECT chat_id, username FROM telegram_users WHERE bot = $1 AND active",
        )
        .bind(bot)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows)
    }

    /// Soft-deactivate subscribers of `bot` that permanently failed to receive
    /// messages (blocked the bot / chat not found). Returns rows affected.
    pub async fn deactivate_telegram_users(&self, bot: &str, chat_ids: &[String]) -> Result<u64> {
        if chat_ids.is_empty() {
            return Ok(0);
        }
        let res = sqlx::query(
            "UPDATE telegram_users SET active = FALSE, blocked_at = NOW() \
             WHERE bot = $1 AND chat_id = ANY($2)",
        )
        .bind(bot)
        .bind(chat_ids)
        .execute(&self.pool)
        .await?;
        Ok(res.rows_affected())
    }
}
