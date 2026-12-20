//! Bet execution shared by every entry path (bet scan, WS alerts).
//!
//! [`size_bet`] is the pure money math. [`BetExecutor`] picks the strategy
//! that takes a signal and places the bet: prediction log, DB insert and
//! metrics happen in one place, so every path records the same things.

use anyhow::Result;

use crate::scanner::signal::Signal;
use crate::state::AppState;
use crate::strategy::StrategyProfile;
use polymarket_common::format;
use polymarket_common::metrics;
use polymarket_common::storage::portfolio::NewBet;

/// Execution costs applied to every simulated fill.
#[derive(Debug, Clone, Copy)]
pub struct TradeCosts {
    pub slippage_pct: f64,
    pub fee_pct: f64,
}

/// A stake sized for one strategy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sizing {
    pub kelly_size: f64,
    /// Stake before fees (strategy bankroll × kelly).
    pub bet_amount: f64,
    /// Fill price after slippage, capped at 0.99.
    pub slipped_price: f64,
    pub shares: f64,
    pub fee: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SizeReject {
    /// The strategy's edge/confidence/kelly thresholds rejected the signal.
    Thresholds,
    KellyBelowMin {
        raw_bet: f64,
    },
    InsufficientBankroll {
        total_cost: f64,
    },
}

/// Size `signal` for `strat` given the strategy's current bankroll.
pub fn size_bet(
    signal: &Signal,
    strat: &StrategyProfile,
    strat_bankroll: f64,
    costs: TradeCosts,
) -> Result<Sizing, SizeReject> {
    let accepted = strat.evaluate(signal).ok_or(SizeReject::Thresholds)?;
    let bet_amount = strat_bankroll * accepted.kelly_size;
    if bet_amount < strat.min_bet {
        return Err(SizeReject::KellyBelowMin {
            raw_bet: bet_amount,
        });
    }
    let slipped_price = (signal.current_price * (1.0 + costs.slippage_pct)).min(0.99);
    let fee = bet_amount * costs.fee_pct;
    let total_cost = bet_amount + fee;
    if total_cost > strat_bankroll {
        return Err(SizeReject::InsufficientBankroll { total_cost });
    }
    Ok(Sizing {
        kelly_size: accepted.kelly_size,
        bet_amount,
        slipped_price,
        shares: bet_amount / slipped_price,
        fee,
    })
}

/// A signal matched to the strategy that will bet it.
pub struct PendingBet<'a> {
    pub signal: &'a Signal,
    pub strat: &'a StrategyProfile,
    pub sizing: Sizing,
}

/// Portfolio state right after a placement, for notifications.
/// A value is `None` when its query failed; the bet is saved regardless.
#[derive(Debug, PartialEq)]
pub struct Placed {
    pub strat_bankroll: Option<f64>,
    pub open_count: Option<usize>,
    pub strat_signals_today: Option<usize>,
}

impl Placed {
    fn from_reads(
        strat_bankroll: Result<f64>,
        open_count: Result<usize>,
        strat_signals_today: Result<usize>,
    ) -> Self {
        Self {
            strat_bankroll: ok_or_warn("strategy bankroll", strat_bankroll),
            open_count: ok_or_warn("open bets", open_count),
            strat_signals_today: ok_or_warn("strategy signals today", strat_signals_today),
        }
    }

    pub fn bankroll_text(&self) -> String {
        self.strat_bankroll
            .map_or_else(|| "unknown".into(), |b| format!("€{b:.2}"))
    }

    pub fn open_text(&self) -> String {
        count_text(self.open_count)
    }

    pub fn signals_today_text(&self) -> String {
        count_text(self.strat_signals_today)
    }
}

fn ok_or_warn<T>(what: &str, read: Result<T>) -> Option<T> {
    read.inspect_err(|e| tracing::warn!(what, err = format!("{e:#}"), "Read after bet failed"))
        .ok()
}

fn count_text(n: Option<usize>) -> String {
    n.map_or_else(|| "?".into(), |n| n.to_string())
}

pub struct BetExecutor<'a> {
    state: &'a AppState,
}

impl<'a> BetExecutor<'a> {
    pub fn new(state: &'a AppState) -> Self {
        Self { state }
    }

    fn costs(&self) -> TradeCosts {
        TradeCosts {
            slippage_pct: self.state.cfg.slippage_pct,
            fee_pct: self.state.cfg.fee_pct,
        }
    }

    /// The first strategy (in configured order) with daily capacity that
    /// accepts and can afford `signal`. Every rejection is logged and pushed
    /// to `rejections` as a one-line summary.
    pub async fn select<'s>(
        &self,
        signal: &'s Signal,
        rejections: &mut Vec<String>,
    ) -> Result<Option<PendingBet<'s>>>
    where
        'a: 's,
    {
        let portfolio = &self.state.portfolio;
        for strat in &self.state.strategies {
            let sent = portfolio.strategy_signals_today(&strat.name).await?;
            if sent >= strat.max_signals_per_day {
                tracing::info!(
                    strategy = %strat.name,
                    market = %signal.question,
                    sent = sent,
                    max = strat.max_signals_per_day,
                    "Strategy rejected signal (daily limit)"
                );
                continue;
            }

            let strat_bankroll = portfolio.strategy_bankroll(&strat.name).await?;
            let why = match size_bet(signal, strat, strat_bankroll, self.costs()) {
                Ok(sizing) => {
                    return Ok(Some(PendingBet {
                        signal,
                        strat,
                        sizing,
                    }));
                }
                Err(SizeReject::Thresholds) => {
                    let eff_edge = signal.edge * signal.confidence;
                    tracing::info!(
                        strategy = %strat.name,
                        market = %signal.question,
                        eff_edge = format_args!("+{:.1}%", eff_edge * 100.0),
                        conf = format_args!("{:.0}%", signal.confidence * 100.0),
                        min_edge = format_args!("{:.0}%", strat.min_effective_edge * 100.0),
                        min_conf = format_args!("{:.0}%", strat.min_confidence * 100.0),
                        "Strategy rejected signal (below thresholds)"
                    );
                    format!(
                        "edge {:.1}%/conf {:.0}%",
                        eff_edge * 100.0,
                        signal.confidence * 100.0
                    )
                }
                Err(SizeReject::KellyBelowMin { raw_bet }) => {
                    tracing::info!(
                        strategy = %strat.name,
                        market = %signal.question,
                        kelly_bet = format_args!("€{raw_bet:.2}"),
                        min_bet = format_args!("€{:.2}", strat.min_bet),
                        "Strategy rejected signal (kelly below min)"
                    );
                    format!("kelly €{raw_bet:.2} < min €{:.2}", strat.min_bet)
                }
                Err(SizeReject::InsufficientBankroll { total_cost }) => {
                    tracing::warn!(
                        strategy = %strat.name,
                        bankroll = format_args!("€{strat_bankroll:.2}"),
                        cost = format_args!("€{total_cost:.2}"),
                        "Insufficient strategy bankroll"
                    );
                    format!("cost €{total_cost:.2} > bankroll €{strat_bankroll:.2}")
                }
            };
            rejections.push(format!(
                "{} {}: {why}",
                strat.label(),
                format::truncate(&signal.question, 40),
            ));
        }
        Ok(None)
    }

    /// Log the prediction, insert the bet (debiting bankroll and counters)
    /// and record bet/bankroll/open-bet metrics. `Err` means no bet was saved.
    pub async fn place(&self, pb: &PendingBet<'_>) -> Result<Placed> {
        let portfolio = &self.state.portfolio;
        let (signal, strat, z) = (pb.signal, pb.strat, &pb.sizing);
        let source = signal.source.as_str();

        // Log prediction for Brier score tracking
        let _ = portfolio
            .log_prediction(
                &signal.market_id,
                source,
                signal.prior,
                signal.estimated_prob,
                signal.estimated_prob,
                signal.confidence,
                signal.edge,
            )
            .await;

        portfolio
            .place_bet(&NewBet {
                market_id: signal.market_id.clone(),
                question: signal.question.clone(),
                side: signal.side,
                entry_price: signal.current_price,
                slipped_price: z.slipped_price,
                shares: z.shares,
                cost: z.bet_amount,
                fee: z.fee,
                estimated_prob: signal.estimated_prob,
                confidence: signal.confidence,
                edge: signal.edge,
                kelly_size: z.kelly_size,
                reasoning: signal.reasoning.clone(),
                end_date: signal.end_date.clone(),
                context: Some(signal.context.clone()),
                strategy: strat.name.clone(),
                source: source.to_string(),
                url: signal.polymarket_url.clone(),
                event_slug: signal.event_slug.clone(),
                features: signal.features.clone(),
                copy_ref: None,
                category: None,
            })
            .await?;

        metrics::record_bet(&strat.name, source, z.bet_amount);
        let placed = Placed::from_reads(
            portfolio.strategy_bankroll(&strat.name).await,
            portfolio.open_bets().await.map(|b| b.len()),
            portfolio.strategy_signals_today(&strat.name).await,
        );
        if let Some(bankroll) = placed.strat_bankroll {
            metrics::record_bankroll(&strat.name, bankroll);
        }
        if let Some(open) = placed.open_count {
            metrics::record_open_bets(open as u64);
        }
        tracing::info!(
            strategy = %strat.name,
            market = %signal.question,
            side = %signal.side,
            cost = format_args!("€{:.2}", z.bet_amount),
            edge = format_args!("+{:.1}%", signal.edge * 100.0),
            bankroll = %placed.bankroll_text(),
            "Bet placed"
        );
        Ok(placed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scanner::signal::Signal;
    use crate::strategy::StrategyProfile;
    use polymarket_common::signal::SignalSource;
    use polymarket_common::storage::portfolio::{BetContext, BetSide};

    fn signal(edge: f64, confidence: f64, price: f64, prob: f64) -> Signal {
        Signal {
            market_id: "m".into(),
            question: "Q?".into(),
            side: BetSide::Yes,
            current_price: price,
            estimated_prob: prob,
            confidence,
            edge,
            kelly_size: 0.0,
            reasoning: String::new(),
            end_date: None,
            volume: 1000.0,
            polymarket_url: String::new(),
            prior: price,
            combined_lr: 1.0,
            news_matched_count: 0,
            source: SignalSource::LlmConsensus,
            days_to_expiry: 2.0,
            event_slug: None,
            context: BetContext::default(),
            features: None,
        }
    }

    fn strat(kelly: f64, min_bet: f64) -> StrategyProfile {
        StrategyProfile {
            name: "s".into(),
            kelly_fraction: kelly,
            min_effective_edge: 0.01,
            min_confidence: 0.1,
            max_signals_per_day: 10,
            min_bet,
        }
    }

    #[test]
    fn placed_keeps_the_reads_that_succeeded() {
        let placed = Placed::from_reads(Err(anyhow::anyhow!("db down")), Ok(3), Ok(2));
        assert_eq!(
            placed,
            Placed {
                strat_bankroll: None,
                open_count: Some(3),
                strat_signals_today: Some(2),
            }
        );
    }

    #[test]
    fn placed_texts_show_missing_values_as_unknown() {
        let known = Placed::from_reads(Ok(12.5), Ok(3), Ok(2));
        assert_eq!(known.bankroll_text(), "€12.50");
        assert_eq!(known.open_text(), "3");
        assert_eq!(known.signals_today_text(), "2");

        let failed = || Err(anyhow::anyhow!("db down"));
        let missing = Placed::from_reads(Err(anyhow::anyhow!("db down")), failed(), failed());
        assert_eq!(missing.bankroll_text(), "unknown");
        assert_eq!(missing.open_text(), "?");
        assert_eq!(missing.signals_today_text(), "?");
    }

    const COSTS: TradeCosts = TradeCosts {
        slippage_pct: 0.02,
        fee_pct: 0.01,
    };

    #[test]
    fn rejects_below_strategy_thresholds() {
        let s = signal(0.001, 0.9, 0.5, 0.501);
        assert_eq!(
            size_bet(&s, &strat(0.25, 1.0), 100.0, COSTS),
            Err(SizeReject::Thresholds)
        );
    }

    #[test]
    fn rejects_kelly_stake_below_min_bet() {
        let s = signal(0.2, 0.9, 0.4, 0.6);
        let r = size_bet(&s, &strat(0.25, 50.0), 100.0, COSTS);
        assert!(matches!(r, Err(SizeReject::KellyBelowMin { raw_bet }) if raw_bet < 50.0));
    }

    #[test]
    fn rejects_when_cost_plus_fee_exceeds_bankroll() {
        let s = signal(0.98, 0.99, 0.01, 0.99);
        let costs = TradeCosts {
            slippage_pct: 0.0,
            fee_pct: 0.05,
        };
        let r = size_bet(&s, &strat(1.0, 1.0), 100.0, costs);
        assert!(
            matches!(r, Err(SizeReject::InsufficientBankroll { total_cost }) if total_cost > 100.0)
        );
    }

    #[test]
    fn sizes_accepted_bet_with_slippage_and_fee() {
        let s = signal(0.2, 0.9, 0.4, 0.6);
        let st = strat(0.25, 1.0);
        let kelly = st.evaluate(&s).unwrap().kelly_size;
        let z = size_bet(&s, &st, 200.0, COSTS).unwrap();
        assert!((z.kelly_size - kelly).abs() < 1e-12);
        assert!((z.bet_amount - 200.0 * kelly).abs() < 1e-9);
        assert!((z.slipped_price - 0.408).abs() < 1e-12);
        assert!((z.shares - z.bet_amount / 0.408).abs() < 1e-9);
        assert!((z.fee - z.bet_amount * 0.01).abs() < 1e-12);
    }

    #[test]
    fn slipped_price_caps_at_99c() {
        let s = signal(0.02, 0.9, 0.98, 0.999);
        let z = size_bet(&s, &strat(1.0, 0.01), 1000.0, COSTS).unwrap();
        assert_eq!(z.slipped_price, 0.99);
    }
}
