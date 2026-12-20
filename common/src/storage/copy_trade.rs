//! Copy-trade database methods on [`PgPortfolio`].
//!
//! Lives in `src/storage/copy_trade.rs` as a sibling to `postgres.rs`.
//! Private postgres internals (`pool`, `FollowedTraderRow`) are exposed via
//! `pub(super)` so this module can access them without a full visibility bump.

use crate::polymarket::PolymarketClient;
use std::collections::HashMap;

use anyhow::{Context, Result};

use super::portfolio::Bet;
use super::postgres::{FollowedTrader, FollowedTraderRow, NewCopyTradeEvent, PgPortfolio};

/// Leaderboard stats to write for a followed trader — grouped to avoid a long
/// positional argument list on `update_trader_stats`.
pub struct TraderStatsUpdate<'a> {
    pub rank: Option<i32>,
    pub pnl: Option<f64>,
    pub pnl_month: Option<f64>,
    pub volume: Option<f64>,
    pub username: Option<&'a str>,
}

impl PgPortfolio {
    /// Upsert a trader into `followed_traders`.
    ///
    /// On conflict (same `proxy_wallet`) the stats columns are refreshed and
    /// the trader is reactivated so stale deactivations are recovered.
    pub async fn add_followed_trader(
        &self,
        wallet: &str,
        username: Option<&str>,
        source: &str,
        rank: Option<i32>,
        pnl: Option<f64>,
        volume: Option<f64>,
    ) -> Result<()> {
        sqlx::query(
            "INSERT INTO followed_traders \
               (proxy_wallet, username, source, rank, pnl, volume, active) \
             VALUES ($1, $2, $3, $4, $5, $6, TRUE) \
             ON CONFLICT (proxy_wallet) DO UPDATE SET \
               username   = COALESCE(EXCLUDED.username, followed_traders.username), \
               source     = EXCLUDED.source, \
               rank       = EXCLUDED.rank, \
               pnl        = EXCLUDED.pnl, \
               volume     = EXCLUDED.volume, \
               active     = TRUE",
        )
        .bind(wallet)
        .bind(username)
        .bind(source)
        .bind(rank)
        .bind(pnl)
        .bind(volume)
        .execute(&self.pool)
        .await
        .context("add_followed_trader")?;
        Ok(())
    }

    /// Return all traders with `active = true`.
    pub async fn get_active_traders(&self) -> Result<Vec<FollowedTrader>> {
        self.fetch_traders("WHERE active = TRUE ORDER BY rank ASC NULLS LAST")
            .await
            .context("get_active_traders")
    }

    /// Traders we used to follow, most recently added first.
    pub async fn get_past_traders(&self) -> Result<Vec<FollowedTrader>> {
        self.fetch_traders("WHERE active = FALSE ORDER BY added_at DESC")
            .await
            .context("get_past_traders")
    }

    /// Traders to poll: everyone followed, plus unfollowed ones whose bets we
    /// still hold and must sell when they do.
    pub async fn get_watched_traders(&self) -> Result<Vec<FollowedTrader>> {
        self.fetch_traders(
            "WHERE active = TRUE OR EXISTS ( \
               SELECT 1 FROM bets b WHERE b.resolved = FALSE \
                 AND b.strategy = 'copy:' || LEFT(followed_traders.proxy_wallet, 8)) \
             ORDER BY rank ASC NULLS LAST",
        )
        .await
        .context("get_watched_traders")
    }

    async fn fetch_traders(&self, filter: &'static str) -> Result<Vec<FollowedTrader>> {
        let rows: Vec<FollowedTraderRow> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT id, proxy_wallet, username, source, rank, pnl, pnl_month, volume, win_rate, \
                    added_at, last_checked_at, active \
             FROM followed_traders {filter}"
        )))
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(|r| r.into_trader()).collect())
    }

    /// Insert a new event into `copy_trade_events`.
    pub async fn save_copy_trade_event(&self, event: &NewCopyTradeEvent) -> Result<()> {
        sqlx::query(
            "INSERT INTO copy_trade_events \
               (trader_wallet, market_id, condition_id, side, price, size_usd, tx_hash) \
             VALUES ($1, $2, $3, $4, $5, $6, $7)",
        )
        .bind(&event.trader_wallet)
        .bind(&event.market_id)
        .bind(&event.condition_id)
        .bind(&event.side)
        .bind(event.price)
        .bind(event.size_usd)
        .bind(&event.tx_hash)
        .execute(&self.pool)
        .await
        .context("save_copy_trade_event")?;
        Ok(())
    }

    /// Refresh leaderboard stats (rank, pnl, volume, username) for a trader.
    ///
    /// Unlike [`add_followed_trader`](Self::add_followed_trader) this does not
    /// touch `source` or `active`, so a deactivated trader stays deactivated.
    pub async fn update_trader_stats(
        &self,
        wallet: &str,
        stats: TraderStatsUpdate<'_>,
    ) -> Result<()> {
        sqlx::query(
            "UPDATE followed_traders SET \
               rank      = $1, \
               pnl       = $2, \
               pnl_month = $3, \
               volume    = $4, \
               username  = COALESCE($5, username) \
             WHERE proxy_wallet = $6",
        )
        .bind(stats.rank)
        .bind(stats.pnl)
        .bind(stats.pnl_month)
        .bind(stats.volume)
        .bind(stats.username)
        .bind(wallet)
        .execute(&self.pool)
        .await
        .context("update_trader_stats")?;
        Ok(())
    }

    /// Set the `username` field for a trader (backfill / refresh).
    pub async fn update_trader_username(&self, wallet: &str, username: &str) -> Result<()> {
        sqlx::query("UPDATE followed_traders SET username = $1 WHERE proxy_wallet = $2")
            .bind(username)
            .bind(wallet)
            .execute(&self.pool)
            .await
            .context("update_trader_username")?;
        Ok(())
    }

    /// Stamp `last_checked_at = NOW()` for the given trader wallet.
    pub async fn update_trader_checked(&self, wallet: &str) -> Result<()> {
        sqlx::query("UPDATE followed_traders SET last_checked_at = NOW() WHERE proxy_wallet = $1")
            .bind(wallet)
            .execute(&self.pool)
            .await
            .context("update_trader_checked")?;
        Ok(())
    }

    /// Stop following a trader, ignoring letter case. `false` when they were
    /// not followed.
    pub async fn deactivate_trader(&self, wallet: &str) -> Result<bool> {
        let done = sqlx::query(
            "UPDATE followed_traders SET active = FALSE \
             WHERE LOWER(proxy_wallet) = LOWER($1) AND active",
        )
        .bind(wallet)
        .execute(&self.pool)
        .await
        .context("deactivate_trader")?;
        Ok(done.rows_affected() > 0)
    }

    /// Return `true` if an identical trade (same trader, market, side, price) has
    /// already been recorded in `copy_trade_events`.  Used to avoid duplicates.
    pub async fn is_copy_trade_seen(
        &self,
        trader_wallet: &str,
        market_id: &str,
        side: &str,
        price: f64,
    ) -> Result<bool> {
        let row: Option<(i32,)> = sqlx::query_as(
            "SELECT id FROM copy_trade_events \
             WHERE trader_wallet = $1 AND market_id = $2 AND side = $3 AND price = $4 \
             LIMIT 1",
        )
        .bind(trader_wallet)
        .bind(market_id)
        .bind(side)
        .bind(price)
        .fetch_optional(&self.pool)
        .await
        .context("is_copy_trade_seen")?;
        Ok(row.is_some())
    }

    /// Look up a single trader by wallet address, ignoring letter case.
    pub async fn get_trader_by_wallet(&self, wallet: &str) -> Result<Option<FollowedTrader>> {
        let row: Option<FollowedTraderRow> = sqlx::query_as(
            "SELECT id, proxy_wallet, username, source, rank, pnl, pnl_month, volume, win_rate, \
                    added_at, last_checked_at, active \
             FROM followed_traders WHERE LOWER(proxy_wallet) = LOWER($1) \
             ORDER BY active DESC LIMIT 1",
        )
        .bind(wallet)
        .fetch_optional(&self.pool)
        .await
        .context("get_trader_by_wallet")?;
        Ok(row.map(|r| r.into_trader()))
    }

    /// Get W/L/PnL record for bets placed under a copy-trader strategy.
    pub async fn copy_trader_record(&self, strategy_name: &str) -> Result<(usize, usize, f64)> {
        let rows: Vec<(Option<bool>, Option<f64>)> =
            sqlx::query_as("SELECT won, pnl FROM bets WHERE strategy = $1 AND resolved = true")
                .bind(strategy_name)
                .fetch_all(&self.pool)
                .await
                .context("copy_trader_record")?;

        let wins = rows.iter().filter(|(w, _)| *w == Some(true)).count();
        let losses = rows.iter().filter(|(w, _)| *w == Some(false)).count();
        // An empty f64 `sum` is -0.0, which would print as "-0.00".
        let pnl = rows.iter().filter_map(|(_, p)| *p).fold(0.0, |a, p| a + p);
        Ok((wins, losses, pnl))
    }

    /// Build the stats row of each trader, counting their bets in `open_bets`.
    pub async fn rows_for(
        &self,
        traders: &[FollowedTrader],
        open_bets: &[Bet],
    ) -> Vec<crate::format::TraderRow> {
        let open_by_strat: HashMap<&str, usize> =
            open_bets.iter().fold(HashMap::new(), |mut acc, b| {
                *acc.entry(b.strategy.as_str()).or_insert(0) += 1;
                acc
            });
        let mut rows = Vec::with_capacity(traders.len());
        for t in traders {
            let short = &t.proxy_wallet[..8.min(t.proxy_wallet.len())];
            let name = t.username.as_deref().unwrap_or(short).to_string();
            let strat = format!("copy:{short}");
            let bankroll = self.strategy_bankroll(&strat).await.unwrap_or(0.0);
            let starting_bankroll = self.strategy_starting_bankroll(&strat).await.unwrap_or(0.0);
            let (wins, losses, pnl) = self.copy_trader_record(&strat).await.unwrap_or((0, 0, 0.0));
            let open_count = open_by_strat.get(strat.as_str()).copied().unwrap_or(0);
            rows.push(crate::format::TraderRow {
                name,
                wallet: t.proxy_wallet.clone(),
                wallet_short: short.to_string(),
                rank: t.rank,
                poly_pnl: t.pnl,
                poly_pnl_month: t.pnl_month,
                bankroll,
                starting_bankroll,
                wins,
                losses,
                pnl,
                open: open_count,
            });
        }
        rows
    }

    /// Build aggregate copy-trading stats for the /stats command.
    pub async fn stats_summary_copy(&self, pm: &PolymarketClient) -> Result<String> {
        let traders = self.get_active_traders().await?;
        let open_bets = self.open_bets().await.unwrap_or_default();
        let trader_rows = self.rows_for(&traders, &open_bets).await;

        let total_bankroll: f64 = trader_rows.iter().map(|r| r.bankroll).sum();
        let total_starting: f64 = trader_rows.iter().map(|r| r.starting_bankroll).sum();
        let total_wins: usize = trader_rows.iter().map(|r| r.wins).sum();
        let total_losses: usize = trader_rows.iter().map(|r| r.losses).sum();
        let total_pnl: f64 = trader_rows.iter().map(|r| r.pnl).sum();

        let open_count = open_bets
            .iter()
            .filter(|b| b.ledger() == crate::storage::portfolio::Ledger::Copy)
            .count();

        let (unrealized, exposure) = if open_count > 0 {
            let (_, copy) = self.live_unrealized(pm).await;
            copy
        } else {
            (0.0, 0.0)
        };

        let data = crate::format::CopyStatsData {
            traders: trader_rows.len(),
            total_bankroll,
            starting_bankroll: total_starting,
            wins: total_wins,
            losses: total_losses,
            pnl: total_pnl,
            open: open_count,
            unrealized,
            exposure,
            trader_rows,
        };

        Ok(crate::format::format_copy_stats(&data))
    }
}
