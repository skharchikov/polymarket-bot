//! Summaries for Telegram commands and daily reports (data gathered here, rendered by `crate::format`).

use anyhow::Result;
use chrono::Utc;

use super::portfolio::{Bet, Ledger};
use super::postgres::PgPortfolio;
use crate::format::{self, BrierRow, DailyReport};
use crate::polymarket::PolymarketClient;

impl PgPortfolio {
    /// Build a stats summary string for /stats command.
    #[tracing::instrument(skip(self, pm))]
    pub async fn stats_summary(&self, pm: &PolymarketClient) -> Result<String> {
        self.stats_summary_inner(pm, true).await
    }

    pub async fn stats_summary_ml_only(&self, pm: &PolymarketClient) -> Result<String> {
        self.stats_summary_inner(pm, false).await
    }

    pub(super) async fn stats_summary_inner(
        &self,
        pm: &PolymarketClient,
        include_copy: bool,
    ) -> Result<String> {
        let starting = self.starting_bankroll().await?;
        let resolved = self.resolved_bets().await?;
        let open = self.open_bets().await?;

        // Read active strategies from portfolio (set by init_strategy_bankrolls)
        let strat_str = self.get_text("active_strategies").await?;
        let strategies: Vec<String> = if strat_str.is_empty() {
            vec![
                "aggressive".into(),
                "balanced".into(),
                "conservative".into(),
            ]
        } else {
            strat_str.split(',').map(|s| s.trim().to_string()).collect()
        };
        // Build per-strategy stats
        let mut strat_stats = Vec::new();
        let mut total_bankroll = 0.0_f64;
        let mut total_pnl = 0.0_f64;
        let mut total_wins = 0_usize;
        let mut total_losses = 0_usize;
        let mut total_open = 0_usize;

        for strat in &strategies {
            let s_resolved: Vec<_> = resolved.iter().filter(|b| &b.strategy == strat).collect();
            let s_open_count = open.iter().filter(|b| &b.strategy == strat).count();
            let s_wins = s_resolved.iter().filter(|b| b.won == Some(true)).count();
            let s_losses = s_resolved.iter().filter(|b| b.won == Some(false)).count();
            let s_pnl: f64 = s_resolved.iter().filter_map(|b| b.pnl).sum();
            let s_bankroll = self.strategy_bankroll(strat).await?;
            let s_starting = self.strategy_starting_bankroll(strat).await.unwrap_or(0.0);
            let s_roi = if s_starting > 0.0 {
                s_pnl / s_starting * 100.0
            } else {
                0.0
            };

            total_bankroll += s_bankroll;
            total_pnl += s_pnl;
            total_wins += s_wins;
            total_losses += s_losses;
            total_open += s_open_count;

            strat_stats.push(crate::format::StratStats {
                name: strat.clone(),
                bankroll: s_bankroll,
                roi: s_roi,
                pnl: s_pnl,
                wins: s_wins,
                losses: s_losses,
                open: s_open_count,
            });
        }

        // Per-source breakdown
        let all_resolved: Vec<&Bet> = resolved.iter().collect();
        let mut source_stats = Vec::new();
        for src in &["xgboost", "llm_consensus"] {
            let src_bets: Vec<_> = all_resolved.iter().filter(|b| b.source == *src).collect();
            if src_bets.is_empty() {
                continue;
            }
            let src_wins = src_bets.iter().filter(|b| b.won == Some(true)).count();
            let src_losses = src_bets.iter().filter(|b| b.won == Some(false)).count();
            let src_pnl: f64 = src_bets.iter().filter_map(|b| b.pnl).sum();
            source_stats.push(crate::format::SourceStats {
                name: src.to_string(),
                wins: src_wins,
                losses: src_losses,
                pnl: src_pnl,
            });
        }

        // Fetch live unrealized PnL from current market prices (split ML vs copy)
        let ((ml_unrealized, ml_exposure), (copy_unrealized, copy_exposure)) = if !open.is_empty() {
            self.live_unrealized(pm).await
        } else {
            ((0.0, 0.0), (0.0, 0.0))
        };

        let copy_trade = if include_copy {
            // Copy-trade aggregate
            let active_traders = self.get_active_traders().await.unwrap_or_default();
            let copy_traders = active_traders.len();
            let mut copy_bankroll = 0.0_f64;
            for trader in &active_traders {
                let short = &trader.proxy_wallet[..8.min(trader.proxy_wallet.len())];
                let strat = format!("copy:{short}");
                copy_bankroll += self.strategy_bankroll(&strat).await.unwrap_or(0.0);
            }
            let copy_resolved: Vec<_> = resolved
                .iter()
                .filter(|b| b.ledger() == Ledger::Copy)
                .collect();
            let copy_open = open.iter().filter(|b| b.ledger() == Ledger::Copy).count();
            let copy_wins = copy_resolved.iter().filter(|b| b.won == Some(true)).count();
            let copy_losses = copy_resolved
                .iter()
                .filter(|b| b.won == Some(false))
                .count();
            let copy_pnl: f64 = copy_resolved.iter().filter_map(|b| b.pnl).sum();
            Some(crate::format::CopyTradeSummary {
                traders: copy_traders,
                open: copy_open,
                wins: copy_wins,
                losses: copy_losses,
                pnl: copy_pnl,
                bankroll: copy_bankroll,
                unrealized: copy_unrealized,
                exposure: copy_exposure,
            })
        } else {
            let _ = (copy_unrealized, copy_exposure);
            None
        };

        let stats_data = crate::format::StatsData {
            ml_bankroll: total_bankroll,
            starting,
            total_pnl,
            total_wins,
            total_losses,
            total_open,
            ml_unrealized,
            ml_exposure,
            strategies: strat_stats,
            sources: source_stats,
            copy_trade,
        };

        Ok(crate::format::format_stats(&stats_data))
    }

    /// Build a summary of open ML bets for /open command.
    #[tracing::instrument(skip(self, pm))]
    pub async fn open_bets_summary(&self, pm: &PolymarketClient) -> Result<String> {
        self.open_bets_summary_filtered(pm, false).await
    }

    /// Build a summary of open copy-trade positions for /positions command.
    #[tracing::instrument(skip(self, pm))]
    pub async fn open_copy_summary(&self, pm: &PolymarketClient) -> Result<String> {
        self.open_bets_summary_filtered(pm, true).await
    }

    pub(super) async fn open_bets_summary_filtered(
        &self,
        pm: &PolymarketClient,
        copy_only: bool,
    ) -> Result<String> {
        use crate::format::{self, OpenBetView};

        let all_open = self.open_bets().await?;
        let open: Vec<_> = all_open
            .iter()
            .filter(|b| (b.ledger() == Ledger::Copy) == copy_only)
            .collect();

        let empty_msg = if copy_only {
            "📭 No open copy-trade positions"
        } else {
            "📭 No open model positions"
        };
        if open.is_empty() {
            return Ok(empty_msg.to_string());
        }

        let ids: Vec<&str> = open.iter().map(|b| b.market_id.as_str()).collect();
        let prices = pm.yes_prices(&ids).await;

        let views: Vec<OpenBetView> = open
            .iter()
            .zip(prices)
            .map(|(bet, yes_price)| {
                let poly_url = if bet.url.is_empty() {
                    None
                } else {
                    Some(bet.url.clone())
                };
                OpenBetView {
                    bet,
                    current_yes_price: yes_price,
                    poly_url,
                }
            })
            .collect();

        Ok(format::format_open_bets(&views, false))
    }

    /// Fetch live unrealized PnL and exposure, split into (ml, copy) tuples of (unrealized, exposure).
    pub(super) async fn live_unrealized(&self, pm: &PolymarketClient) -> ((f64, f64), (f64, f64)) {
        let open = match self.open_bets().await {
            Ok(b) => b,
            Err(_) => return ((0.0, 0.0), (0.0, 0.0)),
        };
        if open.is_empty() {
            return ((0.0, 0.0), (0.0, 0.0));
        }

        let ids: Vec<&str> = open.iter().map(|b| b.market_id.as_str()).collect();
        let prices = pm.yes_prices(&ids).await;

        let mut ml_unrealized = 0.0_f64;
        let mut ml_exposure = 0.0_f64;
        let mut copy_unrealized = 0.0_f64;
        let mut copy_exposure = 0.0_f64;

        for (bet, yes_price) in open.iter().zip(prices) {
            let is_copy = bet.ledger() == Ledger::Copy;
            if is_copy {
                copy_exposure += bet.cost;
            } else {
                ml_exposure += bet.cost;
            }
            if let Some(yp) = yes_price {
                let cur = bet.side.price_from_yes(yp);
                let pnl = bet.shares * cur - bet.cost;
                if is_copy {
                    copy_unrealized += pnl;
                } else {
                    ml_unrealized += pnl;
                }
            }
        }
        (
            (ml_unrealized, ml_exposure),
            (copy_unrealized, copy_exposure),
        )
    }

    /// Build a model accuracy summary for /brier command.
    #[tracing::instrument(skip(self))]
    pub async fn brier_summary(&self) -> Result<String> {
        let rows: Vec<(String, f64, f64, Option<bool>)> = sqlx::query_as(
            "SELECT source, posterior, market_price, outcome FROM prediction_log \
             WHERE resolved = true AND outcome IS NOT NULL AND source != 'copy_trade'",
        )
        .fetch_all(&self.pool)
        .await?;
        let rows: Vec<BrierRow> = rows
            .into_iter()
            .map(|(source, posterior, market_price, outcome)| BrierRow {
                source,
                posterior,
                market_price,
                outcome: outcome.unwrap_or(false),
            })
            .collect();
        Ok(format::format_brier(&rows))
    }

    // --- meta helpers ---

    pub async fn take_snapshot(&self) -> Result<()> {
        #[derive(sqlx::FromRow)]
        struct SnapshotAgg {
            total: i64,
            open_count: i64,
            wins: i64,
            losses: i64,
            total_pnl: f64,
        }
        let agg: SnapshotAgg = sqlx::query_as(
            "SELECT \
               COUNT(*) AS total, \
               COUNT(*) FILTER (WHERE NOT resolved) AS open_count, \
               COUNT(*) FILTER (WHERE won = true) AS wins, \
               COUNT(*) FILTER (WHERE won = false) AS losses, \
               COALESCE(SUM(pnl) FILTER (WHERE resolved), 0) AS total_pnl \
             FROM bets",
        )
        .fetch_one(&self.pool)
        .await?;

        let starting = self.starting_bankroll().await?;
        let bankroll = self.bankroll().await?;
        let roi = if starting > 0.0 {
            (bankroll - starting) / starting * 100.0
        } else {
            0.0
        };
        let today = Utc::now().format("%Y-%m-%d").to_string();

        sqlx::query(
            "INSERT INTO daily_snapshots (date, bankroll, open_bets, total_bets, wins, losses, total_pnl, roi_pct) \
             VALUES ($1,$2,$3,$4,$5,$6,$7,$8)",
        )
        .bind(&today)
        .bind(bankroll)
        .bind(agg.open_count as i32)
        .bind(agg.total as i32)
        .bind(agg.wins as i32)
        .bind(agg.losses as i32)
        .bind(agg.total_pnl)
        .bind(roi)
        .execute(&self.pool)
        .await?;

        Ok(())
    }

    /// Daily portfolio report for subscribers.
    #[tracing::instrument(skip(self))]
    pub async fn daily_summary(&self) -> Result<String> {
        let bankroll = self.bankroll().await?;
        let starting = self.starting_bankroll().await?;

        // Single aggregate query instead of 3 separate SELECT * fetches
        #[derive(sqlx::FromRow)]
        struct DailyAgg {
            total: i64,
            resolved_count: i64,
            wins: i64,
            losses: i64,
            total_pnl: f64,
            total_fees: f64,
            open_count: i64,
            open_exposure: f64,
        }
        let agg: DailyAgg = sqlx::query_as(
            "SELECT \
               COUNT(*) AS total, \
               COUNT(*) FILTER (WHERE resolved) AS resolved_count, \
               COUNT(*) FILTER (WHERE won = true) AS wins, \
               COUNT(*) FILTER (WHERE won = false) AS losses, \
               COALESCE(SUM(pnl) FILTER (WHERE resolved), 0) AS total_pnl, \
               COALESCE(SUM(fee_paid), 0) AS total_fees, \
               COUNT(*) FILTER (WHERE NOT resolved) AS open_count, \
               COALESCE(SUM(cost) FILTER (WHERE NOT resolved), 0) AS open_exposure \
             FROM bets",
        )
        .fetch_one(&self.pool)
        .await?;

        let brier = self.brier_score().await.ok().flatten();
        Ok(format::format_daily_report(&DailyReport {
            bankroll,
            starting,
            total: agg.total,
            resolved_count: agg.resolved_count,
            wins: agg.wins,
            losses: agg.losses,
            total_pnl: agg.total_pnl,
            total_fees: agg.total_fees,
            open_count: agg.open_count,
            open_exposure: agg.open_exposure,
            brier,
        }))
    }

    /// Deep learning summary for LLM — delegates to the same logic from portfolio module.
    #[tracing::instrument(skip(self))]
    pub async fn learning_summary(&self) -> Result<String> {
        use super::portfolio::PortfolioState;
        // Only fetch resolved bets — learning analysis doesn't use open bets
        let bets = self.resolved_bets().await?;
        let starting = self.starting_bankroll().await?;
        let bankroll = self.bankroll().await?;
        let state = PortfolioState {
            starting_bankroll: starting,
            bankroll,
            bets,
            daily_snapshots: Vec::new(),
            signals_sent_today: 0,
            last_signal_date: String::new(),
            last_daily_report_date: String::new(),
        };
        Ok(state.learning_summary())
    }
}
