//! Bet lifecycle: place, resolve, early exit, and open/resolved bet queries.

use anyhow::Result;
use chrono::{DateTime, Utc};

use super::portfolio::{
    Account, Bet, BetContext, BetLive, BetSide, CopyRef, EXIT_FEE_PCT, Ledger, NewBet,
};
use super::postgres::{PgPortfolio, ResolvedBet};
use crate::polymarket::PolymarketClient;

impl PgPortfolio {
    /// Market IDs that already have resolved bets — avoid re-betting.
    pub async fn resolved_bet_market_ids(&self) -> Result<Vec<String>> {
        let rows: Vec<(String,)> =
            sqlx::query_as("SELECT DISTINCT market_id FROM bets WHERE resolved = true")
                .fetch_all(&self.pool)
                .await?;
        Ok(rows.into_iter().map(|r| r.0).collect())
    }

    #[tracing::instrument(skip(self, bet), fields(market_id = %bet.market_id, strategy = %bet.strategy))]
    pub async fn place_bet(&self, bet: &NewBet) -> Result<i32> {
        let side_str = match bet.side {
            BetSide::Yes => "Yes",
            BetSide::No => "No",
        };
        let ctx_json = bet
            .context
            .as_ref()
            .map(|c| serde_json::to_value(c).unwrap_or_default());

        let mut tx = self.pool.begin().await?;

        let copy_ref_json = bet
            .copy_ref
            .as_ref()
            .map(|c| serde_json::to_value(c).unwrap_or_default());

        let row: (i32,) = sqlx::query_as(
            "INSERT INTO bets (market_id, question, side, entry_price, slipped_price, shares, cost, fee_paid, \
             estimated_prob, confidence, edge, kelly_size, reasoning, end_date, context, strategy, source, url, event_slug, copy_ref, category) \
             VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,$21) RETURNING id",
        )
        .bind(&bet.market_id)
        .bind(&bet.question)
        .bind(side_str)
        .bind(bet.entry_price)
        .bind(bet.slipped_price)
        .bind(bet.shares)
        .bind(bet.cost)
        .bind(bet.fee)
        .bind(bet.estimated_prob)
        .bind(bet.confidence)
        .bind(bet.edge)
        .bind(bet.kelly_size)
        .bind(&bet.reasoning)
        .bind(bet.end_date.as_deref())
        .bind(ctx_json)
        .bind(&bet.strategy)
        .bind(&bet.source)
        .bind(&bet.url)
        .bind(bet.event_slug.as_deref())
        .bind(copy_ref_json)
        .bind(bet.category.as_deref())
        .fetch_one(&mut *tx)
        .await?;

        // Deduct bankrolls and increment signal counters in one query. The
        // ledger decides whether the global keys move (ML) or not (copy).
        let ledger = Ledger::of_strategy(&bet.strategy);
        let total_deduction = bet.cost + bet.fee;
        sqlx::query(
            "UPDATE portfolio SET \
               value_f64 = CASE \
                 WHEN key = ANY($1) THEN value_f64 - $2 \
                 WHEN key = ANY($3) THEN value_f64 + 1 \
               END \
             WHERE key = ANY($1) OR key = ANY($3)",
        )
        .bind(ledger.debit_keys(&bet.strategy))
        .bind(total_deduction)
        .bind(ledger.signal_keys(&bet.strategy))
        .execute(&mut *tx)
        .await?;

        // Store feature vector for online learning
        if let Some(features) = &bet.features {
            let features_json = serde_json::to_value(features).unwrap_or_default();
            sqlx::query(
                "INSERT INTO bet_features (bet_id, features) VALUES ($1, $2) ON CONFLICT DO NOTHING",
            )
            .bind(row.0)
            .bind(features_json)
            .execute(&mut *tx)
            .await?;
        }

        tx.commit().await?;

        Ok(row.0)
    }

    #[tracing::instrument(skip(self))]
    pub async fn resolve_bet(&self, market_id: &str, yes_won: bool) -> Result<Option<ResolvedBet>> {
        // Find unresolved bet for this market
        #[derive(sqlx::FromRow)]
        struct OpenBetRow {
            id: i32,
            side: String,
            shares: f64,
            cost: f64,
            fee_paid: f64,
            question: String,
            entry_price: f64,
            edge: f64,
            confidence: f64,
            strategy: String,
            source: String,
        }

        let row: Option<OpenBetRow> = sqlx::query_as(
            "SELECT id, side, shares, cost, fee_paid, question, entry_price, edge, confidence, \
             strategy, source FROM bets WHERE market_id = $1 AND resolved = false LIMIT 1",
        )
        .bind(market_id)
        .fetch_optional(&self.pool)
        .await?;

        let Some(r) = row else {
            return Ok(None);
        };
        let (
            bet_id,
            side_str,
            shares,
            cost,
            entry_fee,
            question,
            entry_price,
            edge,
            confidence,
            strategy,
            source,
        ) = (
            r.id,
            r.side,
            r.shares,
            r.cost,
            r.fee_paid,
            r.question,
            r.entry_price,
            r.edge,
            r.confidence,
            r.strategy,
            r.source,
        );

        let side = if side_str == "Yes" {
            BetSide::Yes
        } else {
            BetSide::No
        };
        let bet_won = match side {
            BetSide::Yes => yes_won,
            BetSide::No => !yes_won,
        };

        let gross_payout = if bet_won { shares } else { 0.0 };
        let exit_fee = gross_payout * EXIT_FEE_PCT;
        let net_payout = gross_payout - exit_fee;
        // PnL includes both entry and exit fees for accurate accounting
        let pnl = net_payout - cost - entry_fee;

        let strat_bankroll_key = format!("bankroll:{strategy}");

        let mut tx = self.pool.begin().await?;

        sqlx::query(
            "UPDATE bets SET resolved = true, won = $1, pnl = $2, fee_paid = fee_paid + $3, \
             resolved_at = NOW() WHERE id = $4",
        )
        .bind(bet_won)
        .bind(pnl)
        .bind(exit_fee)
        .bind(bet_id)
        .execute(&mut *tx)
        .await?;

        // Atomically credit strategy bankroll
        sqlx::query("UPDATE portfolio SET value_f64 = value_f64 + $1 WHERE key = $2")
            .bind(net_payout)
            .bind(&strat_bankroll_key)
            .execute(&mut *tx)
            .await?;

        // Credit the global bankroll ONLY for ML strategies. Copy-trade bets are
        // fully separate from the ML bot: placing one never debits global, so
        // crediting it here would inflate it (this was the source of the drift).
        if Ledger::of_strategy(&strategy).touches_global() {
            sqlx::query("UPDATE portfolio SET value_f64 = value_f64 + $1 WHERE key = 'bankroll'")
                .bind(net_payout)
                .execute(&mut *tx)
                .await?;
        }

        // Read the updated strategy bankroll within the transaction for the return value
        let updated_strat_bankroll: Option<(Option<f64>,)> =
            sqlx::query_as("SELECT value_f64 FROM portfolio WHERE key = $1")
                .bind(&strat_bankroll_key)
                .fetch_optional(&mut *tx)
                .await?;
        let strat_bankroll = updated_strat_bankroll.and_then(|r| r.0).unwrap_or(0.0);

        tx.commit().await?;

        // Gather cumulative stats for the message
        let resolved = self.resolved_bets().await?;
        let wins = resolved.iter().filter(|b| b.won == Some(true)).count();
        let losses = resolved.iter().filter(|b| b.won == Some(false)).count();
        let total_pnl: f64 = resolved.iter().filter_map(|b| b.pnl).sum();
        let strat_resolved: Vec<_> = resolved.iter().filter(|b| b.strategy == strategy).collect();
        let strat_wins = strat_resolved
            .iter()
            .filter(|b| b.won == Some(true))
            .count();
        let strat_losses = strat_resolved
            .iter()
            .filter(|b| b.won == Some(false))
            .count();
        let strat_pnl: f64 = strat_resolved.iter().filter_map(|b| b.pnl).sum();

        Ok(Some(ResolvedBet {
            bet_id,
            question,
            side,
            won: bet_won,
            entry_price,
            cost,
            entry_fee,
            shares,
            edge,
            confidence,
            pnl,
            bankroll: strat_bankroll,
            total_wins: wins,
            total_losses: losses,
            total_pnl,
            strat_wins,
            strat_losses,
            strat_pnl,
            strategy,
            source,
            market_id: market_id.to_string(),
        }))
    }

    /// Early exit: sell a position at current market price (paper trade).
    /// Returns the same ResolvedBet struct as resolve_bet for consistent messaging.
    #[tracing::instrument(skip(self))]
    pub async fn early_exit(
        &self,
        bet_id: i32,
        current_yes_price: f64,
        reason: &str,
    ) -> Result<Option<ResolvedBet>> {
        #[derive(sqlx::FromRow)]
        struct OpenBetRow {
            id: i32,
            market_id: String,
            side: String,
            shares: f64,
            cost: f64,
            fee_paid: f64,
            question: String,
            entry_price: f64,
            edge: f64,
            confidence: f64,
            strategy: String,
            source: String,
        }

        let row: Option<OpenBetRow> = sqlx::query_as(
            "SELECT id, market_id, side, shares, cost, fee_paid, question, entry_price, edge, \
             confidence, strategy, source FROM bets WHERE id = $1 AND resolved = false LIMIT 1",
        )
        .bind(bet_id)
        .fetch_optional(&self.pool)
        .await?;

        let Some(r) = row else {
            return Ok(None);
        };

        let side = if r.side == "Yes" {
            BetSide::Yes
        } else {
            BetSide::No
        };

        // Selling shares at current market price
        let sell_price = side.price_from_yes(current_yes_price);
        let gross_payout = r.shares * sell_price;
        let exit_fee = gross_payout * EXIT_FEE_PCT;
        let net_payout = gross_payout - exit_fee;
        let pnl = net_payout - r.cost - r.fee_paid;

        let bet_won = pnl > 0.0;
        let strat_bankroll_key = format!("bankroll:{}", r.strategy);

        let reasoning = format!("Early exit: {reason}");

        let mut tx = self.pool.begin().await?;

        sqlx::query(
            "UPDATE bets SET resolved = true, won = $1, pnl = $2, fee_paid = fee_paid + $3, \
             reasoning = reasoning || E'\\n' || $4, resolved_at = NOW() WHERE id = $5",
        )
        .bind(bet_won)
        .bind(pnl)
        .bind(exit_fee)
        .bind(&reasoning)
        .bind(r.id)
        .execute(&mut *tx)
        .await?;

        // Atomically credit strategy bankroll with sell proceeds
        sqlx::query("UPDATE portfolio SET value_f64 = value_f64 + $1 WHERE key = $2")
            .bind(net_payout)
            .bind(&strat_bankroll_key)
            .execute(&mut *tx)
            .await?;

        // Credit the global bankroll ONLY for ML strategies (copy is fully
        // separate — placing never debits global). See resolve_bet.
        if Ledger::of_strategy(&r.strategy).touches_global() {
            sqlx::query("UPDATE portfolio SET value_f64 = value_f64 + $1 WHERE key = 'bankroll'")
                .bind(net_payout)
                .execute(&mut *tx)
                .await?;
        }

        // Read the updated strategy bankroll within the transaction for the return value
        let updated_strat_bankroll: Option<(Option<f64>,)> =
            sqlx::query_as("SELECT value_f64 FROM portfolio WHERE key = $1")
                .bind(&strat_bankroll_key)
                .fetch_optional(&mut *tx)
                .await?;
        let strat_bankroll = updated_strat_bankroll.and_then(|r| r.0).unwrap_or(0.0);

        tx.commit().await?;

        let resolved = self.resolved_bets().await?;
        let wins = resolved.iter().filter(|b| b.won == Some(true)).count();
        let losses = resolved.iter().filter(|b| b.won == Some(false)).count();
        let total_pnl: f64 = resolved.iter().filter_map(|b| b.pnl).sum();
        let strat_resolved: Vec<_> = resolved
            .iter()
            .filter(|b| b.strategy == r.strategy)
            .collect();
        let strat_wins = strat_resolved
            .iter()
            .filter(|b| b.won == Some(true))
            .count();
        let strat_losses = strat_resolved
            .iter()
            .filter(|b| b.won == Some(false))
            .count();
        let strat_pnl: f64 = strat_resolved.iter().filter_map(|b| b.pnl).sum();

        Ok(Some(ResolvedBet {
            bet_id: r.id,
            question: r.question,
            side,
            won: bet_won,
            entry_price: r.entry_price,
            cost: r.cost,
            entry_fee: r.fee_paid,
            shares: r.shares,
            edge: r.edge,
            confidence: r.confidence,
            pnl,
            bankroll: strat_bankroll,
            total_wins: wins,
            total_losses: losses,
            total_pnl,
            strat_wins,
            strat_losses,
            strat_pnl,
            strategy: r.strategy,
            source: r.source,
            market_id: r.market_id,
        }))
    }

    /// Backfill missing URLs for existing bets from Gamma API.
    pub async fn backfill_urls(&self, pm: &PolymarketClient) -> Result<usize> {
        let rows: Vec<(i32, String)> =
            sqlx::query_as("SELECT id, market_id FROM bets WHERE url = '' OR url IS NULL")
                .fetch_all(&self.pool)
                .await?;
        if rows.is_empty() {
            return Ok(0);
        }

        let mut filled = 0usize;
        for (id, market_id) in &rows {
            let url = pm.bet_url(market_id).await;

            if let Some(url) = url {
                sqlx::query("UPDATE bets SET url = $1 WHERE id = $2")
                    .bind(&url)
                    .bind(id)
                    .execute(&self.pool)
                    .await?;
                filled += 1;
            }
        }

        tracing::info!(total = rows.len(), filled, "Backfilled bet URLs");
        Ok(filled)
    }

    pub async fn open_bet_market_ids(&self) -> Result<Vec<String>> {
        let rows: Vec<(String,)> = sqlx::query_as(
            "SELECT market_id FROM bets WHERE resolved = false AND strategy NOT LIKE 'copy:%'",
        )
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(|r| r.0).collect())
    }

    pub async fn open_copy_bet_market_ids(&self) -> Result<Vec<String>> {
        let rows: Vec<(String,)> = sqlx::query_as(
            "SELECT market_id FROM bets WHERE resolved = false AND strategy LIKE 'copy:%'",
        )
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(|r| r.0).collect())
    }

    pub async fn open_bet_event_slugs(&self) -> Result<Vec<String>> {
        let rows: Vec<(String,)> = sqlx::query_as(
            "SELECT DISTINCT event_slug FROM bets WHERE resolved = false AND event_slug IS NOT NULL",
        )
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(|r| r.0).collect())
    }

    /// Event slugs with open ML-only bets (excludes copy-trade bets).
    /// Used by the ML bet scan so copy positions don't block new model signals.
    pub async fn open_ml_bet_event_slugs(&self) -> Result<Vec<String>> {
        let rows: Vec<(String,)> = sqlx::query_as(
            "SELECT DISTINCT event_slug FROM bets \
             WHERE resolved = false AND event_slug IS NOT NULL \
             AND strategy NOT LIKE 'copy:%'",
        )
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(|r| r.0).collect())
    }

    pub async fn open_bets(&self) -> Result<Vec<Bet>> {
        self.fetch_bets("SELECT * FROM bets WHERE resolved = false ORDER BY placed_at DESC")
            .await
    }

    pub async fn open_ml_bets(&self) -> Result<Vec<Bet>> {
        self.fetch_bets("SELECT * FROM bets WHERE resolved = false AND strategy NOT LIKE 'copy:%' ORDER BY placed_at DESC")
            .await
    }

    pub async fn resolved_bets(&self) -> Result<Vec<Bet>> {
        self.fetch_bets("SELECT * FROM bets WHERE resolved = true ORDER BY placed_at DESC")
            .await
    }

    pub async fn all_bets(&self) -> Result<Vec<Bet>> {
        self.fetch_bets("SELECT * FROM bets ORDER BY placed_at DESC")
            .await
    }

    /// Fetch one bet by id; `None` if it does not exist.
    pub async fn bet_by_id(&self, id: i32) -> Result<Option<Bet>> {
        let row: Option<BetRow> = sqlx::query_as("SELECT * FROM bets WHERE id = $1")
            .bind(id)
            .fetch_optional(&self.pool)
            .await?;
        Ok(row.map(|r| r.into_bet()))
    }

    /// Live extras for a bet card. A resolved bet gets none.
    ///
    /// `max_signals` is the strategy's daily limit (ignored for copies).
    pub async fn bet_live(
        &self,
        pm: &PolymarketClient,
        bet: &Bet,
        max_signals: Option<usize>,
    ) -> BetLive {
        if bet.resolved {
            return BetLive::default();
        }
        let (price, account) = tokio::join!(
            pm.yes_price(&bet.market_id),
            self.bet_account(bet, max_signals)
        );
        BetLive {
            yes_price: price.ok().flatten(),
            account,
        }
    }

    /// The bankroll behind `bet`; `None` (logged) when it cannot be loaded.
    pub async fn bet_account(&self, bet: &Bet, max_signals: Option<usize>) -> Option<Account> {
        let load = async {
            let bankroll = self.strategy_bankroll(&bet.strategy).await?;
            if bet.ledger() == Ledger::Copy {
                let (wins, losses, pnl) = self.copy_trader_record(&bet.strategy).await?;
                return anyhow::Ok(Account::Trader {
                    wins,
                    losses,
                    pnl,
                    bankroll,
                });
            }
            let (open,): (i64,) = sqlx::query_as(
                "SELECT COUNT(*) FROM bets WHERE strategy = $1 AND resolved = false",
            )
            .bind(&bet.strategy)
            .fetch_one(&self.pool)
            .await?;
            Ok(Account::Strategy {
                bankroll,
                open: open as usize,
                signals_today: self.strategy_signals_today(&bet.strategy).await?,
                max_signals,
            })
        };
        match load.await {
            Ok(a) => Some(a),
            Err(e) => {
                tracing::warn!(
                    err = format!("{e:#}"),
                    bet_id = bet.id,
                    "Failed to load bet account"
                );
                None
            }
        }
    }

    pub(super) async fn fetch_bets(&self, query: &'static str) -> Result<Vec<Bet>> {
        let rows: Vec<BetRow> = sqlx::query_as(query).fetch_all(&self.pool).await?;
        Ok(rows.into_iter().map(|r| r.into_bet()).collect())
    }
}

// --- Row mapping ---

#[derive(sqlx::FromRow)]
pub(super) struct BetRow {
    id: i32,
    market_id: String,
    question: String,
    side: String,
    entry_price: f64,
    slipped_price: f64,
    shares: f64,
    cost: f64,
    fee_paid: f64,
    estimated_prob: f64,
    confidence: f64,
    edge: f64,
    kelly_size: f64,
    reasoning: String,
    end_date: Option<String>,
    context: Option<serde_json::Value>,
    strategy: String,
    source: String,
    url: String,
    event_slug: Option<String>,
    placed_at: DateTime<Utc>,
    resolved: bool,
    won: Option<bool>,
    pnl: Option<f64>,
    resolved_at: Option<DateTime<Utc>>,
    copy_ref: Option<serde_json::Value>,
}

impl BetRow {
    pub(super) fn into_bet(self) -> Bet {
        let side = if self.side == "No" {
            BetSide::No
        } else {
            BetSide::Yes
        };
        let context: Option<BetContext> = self.context.and_then(|v| serde_json::from_value(v).ok());
        let copy_ref: Option<CopyRef> = self.copy_ref.and_then(|v| serde_json::from_value(v).ok());

        Bet {
            id: self.id,
            market_id: self.market_id,
            question: self.question,
            side,
            entry_price: self.entry_price,
            slipped_price: self.slipped_price,
            shares: self.shares,
            cost: self.cost,
            fee_paid: self.fee_paid,
            estimated_prob: self.estimated_prob,
            confidence: self.confidence,
            edge: self.edge,
            kelly_size: self.kelly_size,
            reasoning: self.reasoning,
            end_date: self.end_date,
            context,
            strategy: self.strategy,
            source: self.source,
            url: self.url,
            event_slug: self.event_slug,
            placed_at: self.placed_at,
            resolved: self.resolved,
            won: self.won,
            pnl: self.pnl,
            resolved_at: self.resolved_at,
            copy_ref,
        }
    }
}
