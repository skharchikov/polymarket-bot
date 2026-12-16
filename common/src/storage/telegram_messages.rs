//! Recorded Telegram alert-card message ids, so a later event (close) can
//! re-render the original card in place.

use anyhow::Result;

use super::postgres::PgPortfolio;

impl PgPortfolio {
    /// Remember which message each chat received for `(bot, kind, ref_id)`.
    pub async fn record_cards(
        &self,
        bot: &str,
        kind: &str,
        ref_id: i32,
        delivered: &[(String, i64)],
    ) -> Result<()> {
        for (chat_id, message_id) in delivered {
            sqlx::query(
                "INSERT INTO telegram_messages (bot, chat_id, message_id, kind, ref_id) \
                 VALUES ($1, $2, $3, $4, $5) ON CONFLICT DO NOTHING",
            )
            .bind(bot)
            .bind(chat_id)
            .bind(message_id)
            .bind(kind)
            .bind(ref_id)
            .execute(&self.pool)
            .await?;
        }
        Ok(())
    }

    /// `(chat_id, message_id)` of every recorded card for `(bot, kind, ref_id)`.
    pub async fn cards_for(
        &self,
        bot: &str,
        kind: &str,
        ref_id: i32,
    ) -> Result<Vec<(String, i64)>> {
        let rows: Vec<(String, i64)> = sqlx::query_as(
            "SELECT chat_id, message_id FROM telegram_messages \
             WHERE bot = $1 AND kind = $2 AND ref_id = $3 ORDER BY created_at",
        )
        .bind(bot)
        .bind(kind)
        .bind(ref_id)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows)
    }

    /// Delete recorded cards older than `older_than_days`; returns rows removed.
    pub async fn prune_cards(&self, older_than_days: i32) -> Result<u64> {
        let res = sqlx::query(
            "DELETE FROM telegram_messages WHERE created_at < NOW() - make_interval(days => $1)",
        )
        .bind(older_than_days)
        .execute(&self.pool)
        .await?;
        Ok(res.rows_affected())
    }
}
