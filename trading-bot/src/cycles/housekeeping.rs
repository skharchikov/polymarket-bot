use anyhow::Result;
use std::time::Duration;

use crate::state::AppState;
use crate::strategy;
use polymarket_common::format;
use polymarket_common::metrics;
use polymarket_common::storage::portfolio::{BetSide, Ledger};

/// Curated victory GIFs sent on winning bets.
const VICTORY_GIFS: &[&str] = &[
    "https://media.giphy.com/media/GBtcj090cj3bBSwgJB/giphy.gif",
    "https://media.giphy.com/media/Ud0jIDEksXLhSwufo7/giphy.gif",
    "https://media.giphy.com/media/l4Ep5XhbkPJrgN6JG/giphy.gif",
    "https://media.giphy.com/media/ddHhhUBn25cuQ/giphy.gif",
    "https://media.giphy.com/media/iJgoGwkqb1mmH1mES3/giphy.gif",
    "https://media.giphy.com/media/GxIdtANXpn3qL1FG25/giphy.gif",
    "https://media.giphy.com/media/fUQ4rhUZJYiQsas6WD/giphy.gif",
    "https://media.giphy.com/media/1dMNqVx9Kb12EBjFrc/giphy.gif",
    "https://media.giphy.com/media/RPwrO4b46mOdy/giphy.gif",
    "https://media.giphy.com/media/yoJC2JaiEMoxIhQhY4/giphy.gif",
    "https://media.giphy.com/media/Vu5UbNpjpqfMq2UFg0/giphy.gif",
    "https://media.giphy.com/media/IbZbQr1BiYyOwxySzW/giphy.gif",
];

fn random_victory_gif() -> &'static str {
    use std::time::SystemTime;
    let seed = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_nanos() as usize;
    VICTORY_GIFS[seed % VICTORY_GIFS.len()]
}

pub async fn housekeeping_cycle(state: &AppState) -> Result<()> {
    let portfolio = state.portfolio.as_ref();
    let scanner = &state.scanner;
    let stop_loss_pct = state.cfg.stop_loss_pct;
    let exit_days_before_expiry = state.cfg.exit_days_before_expiry;
    portfolio.reset_daily_if_needed().await?;

    // Check if any open bets have resolved
    let open_ids = portfolio.open_bet_market_ids().await?;

    for market_id in &open_ids {
        tokio::time::sleep(Duration::from_millis(200)).await;
        match scanner.polymarket().resolution(market_id).await {
            Ok(Some(yes_won)) => {
                // Resolve LLM estimates for calibration tracking
                if let Err(e) = portfolio.resolve_estimates(market_id, yes_won).await {
                    tracing::warn!(err = format!("{e:#}"), "Failed to resolve LLM estimates");
                }
                if let Some(r) = portfolio.resolve_bet(market_id, yes_won).await? {
                    let emoji = if r.won { "✅" } else { "❌" };
                    let result_label = if r.won { "WON" } else { "LOST" };
                    let roi = bet_roi(r.pnl, r.cost, r.entry_fee);
                    let strat_label = strategy::strategy_label(&r.strategy);
                    let src_icon = strategy::source_icon(&r.source);
                    let side_emoji = match r.side {
                        BetSide::Yes => "🟢 YES",
                        BetSide::No => "🔴 NO",
                    };
                    let msg = format!(
                        "{emoji} *Bet {result_label}* ({strat_label} {strat})\n\n\
                         📋 _{question}_\n\
                         🎲 Side: *{side}* — {shares:.1} shares @ `{price:.1}¢`\n\
                         {src_icon} Edge: `+{edge:.1}%` | Conf: `{conf:.0}%`\n\
                         💵 Stake: `€{cost:.2}` → PnL: `€{pnl:+.2}` ({roi:+.0}%)\n\n\
                         💰 Strategy bankroll: `€{bankroll:.2}`\n\
                         📊 Strategy: {sw}W/{sl}L `€{sp:+.2}` | All: {wins}W/{losses}L `€{total_pnl:+.2}`",
                        strat = r.strategy,
                        question = r.question,
                        side = side_emoji,
                        shares = r.shares,
                        price = r.entry_price * 100.0,
                        edge = r.edge * 100.0,
                        conf = r.confidence * 100.0,
                        cost = r.cost,
                        pnl = r.pnl,
                        bankroll = r.bankroll,
                        sw = r.strat_wins,
                        sl = r.strat_losses,
                        sp = r.strat_pnl,
                        wins = r.total_wins,
                        losses = r.total_losses,
                        total_pnl = r.total_pnl,
                    );
                    state.broadcaster.broadcast(&msg).await;
                    if r.won && r.cost > 0.0 && r.pnl / r.cost >= 1.5 {
                        let gif = random_victory_gif();
                        state.broadcaster.broadcast_animation(gif).await;
                    }
                    metrics::record_resolution(&r.strategy, r.won, r.pnl);
                    metrics::record_bankroll(&r.strategy, r.bankroll);
                    tracing::info!(
                        market = %market_id,
                        strategy = %r.strategy,
                        source = %r.source,
                        result = result_label,
                        pnl = format_args!("€{:+.2}", r.pnl),
                        bankroll = format_args!("€{:.2}", r.bankroll),
                        "Bet resolved"
                    );
                    // Trigger warm-start retrain — sidecar applies its own threshold
                    // (WARMSTART_TRIGGER_N) and skips if not enough resolved bets yet.
                    scanner.trigger_warmstart().await;
                }
            }
            Ok(None) => {} // still open
            Err(e) => {
                tracing::warn!(market = %market_id, err = format!("{e:#}"), "Resolution check failed");
            }
        }
    }

    // Send daily report if we haven't today
    let has_bets = !portfolio.all_bets().await?.is_empty();
    if portfolio.should_send_daily_report().await? && has_bets {
        portfolio.take_snapshot().await?;
        let report = portfolio.daily_summary().await?;
        state.broadcaster.broadcast(&report).await;
        portfolio.mark_daily_report_sent().await?;
        tracing::info!("Daily report sent");
    }

    // Reload calibration curve with any newly resolved data
    if let Err(e) = scanner.reload_calibration().await {
        tracing::warn!(err = format!("{e:#}"), "Failed to reload calibration curve");
    }

    // Check open ML positions for early exit and report unrealized P&L
    let open_bets: Vec<_> = portfolio
        .open_bets()
        .await?
        .into_iter()
        .filter(|b| b.ledger() == Ledger::Ml)
        .collect();
    if !open_bets.is_empty() {
        let mut views = Vec::new();

        for bet in &open_bets {
            tokio::time::sleep(Duration::from_millis(200)).await;
            let current = match scanner.polymarket().yes_price(&bet.market_id).await {
                Ok(Some(p)) => p,
                Ok(None) => {
                    views.push(format::OpenBetView {
                        bet,
                        current_yes_price: None,
                        poly_url: None,
                    });
                    continue;
                }
                Err(e) => {
                    tracing::debug!(market = %bet.market_id, err = format!("{e:#}"), "Price fetch failed");
                    views.push(format::OpenBetView {
                        bet,
                        current_yes_price: None,
                        poly_url: None,
                    });
                    continue;
                }
            };

            let current_value = match bet.side {
                BetSide::Yes => bet.shares * current,
                BetSide::No => bet.shares * (1.0 - current),
            };
            let unrealized = current_value - bet.cost;

            // --- Early exit checks ---
            let loss_pct = if bet.cost > 0.0 {
                -unrealized / bet.cost
            } else {
                0.0
            };
            let days_left = bet
                .end_date
                .as_ref()
                .map(|d| {
                    chrono::DateTime::parse_from_rfc3339(d)
                        .map(|dt| dt.with_timezone(&chrono::Utc))
                        .or_else(|_| {
                            chrono::NaiveDateTime::parse_from_str(d, "%Y-%m-%dT%H:%M:%SZ")
                                .map(|n| n.and_utc())
                        })
                        .map(|dt| (dt - chrono::Utc::now()).num_days())
                        .unwrap_or(999)
                })
                .unwrap_or(999);

            let exit_reason = if loss_pct >= stop_loss_pct {
                Some(format!(
                    "stop-loss triggered ({:.0}% loss > {:.0}% limit)",
                    loss_pct * 100.0,
                    stop_loss_pct * 100.0
                ))
            } else if exit_days_before_expiry > 0
                && days_left <= exit_days_before_expiry
                && loss_pct >= 0.10
            {
                Some(format!(
                    "expiry exit ({days_left}d left, {:.0}% underwater)",
                    loss_pct * 100.0
                ))
            } else {
                None
            };

            if let Some(reason) = exit_reason {
                match portfolio.early_exit(bet.id, current, &reason).await {
                    Ok(Some(r)) => {
                        let strat_label = strategy::strategy_label(&r.strategy);
                        let side_emoji = match r.side {
                            BetSide::Yes => "🟢 YES",
                            BetSide::No => "🔴 NO",
                        };
                        let msg = format!(
                            "🚨 *Early Exit* ({strat_label} {strat})\n\n\
                             📋 _{question}_\n\
                             🎲 Side: *{side}* — {shares:.1} shares @ `{entry:.1}¢` → `{now:.1}¢`\n\
                             💡 Reason: {reason}\n\
                             💵 PnL: `€{pnl:+.2}`\n\n\
                             💰 Strategy bankroll: `€{bankroll:.2}`\n\
                             📊 Strategy: {sw}W/{sl}L `€{sp:+.2}` | All: {wins}W/{losses}L `€{total_pnl:+.2}`",
                            strat = r.strategy,
                            question = r.question,
                            side = side_emoji,
                            shares = r.shares,
                            entry = r.entry_price * 100.0,
                            now = current * 100.0,
                            pnl = r.pnl,
                            bankroll = r.bankroll,
                            sw = r.strat_wins,
                            sl = r.strat_losses,
                            sp = r.strat_pnl,
                            wins = r.total_wins,
                            losses = r.total_losses,
                            total_pnl = r.total_pnl,
                        );
                        state.broadcaster.broadcast(&msg).await;
                        tracing::info!(
                            market = %bet.question,
                            strategy = %r.strategy,
                            reason = %reason,
                            pnl = format_args!("€{:+.2}", r.pnl),
                            "Early exit executed"
                        );
                    }
                    Ok(None) => {}
                    Err(e) => tracing::error!(err = format!("{e:#}"), "Early exit failed"),
                }
                continue; // Skip adding to open positions report
            }

            views.push(format::OpenBetView {
                bet,
                current_yes_price: Some(current),
                poly_url: None,
            });
        }

        // Cache unrealized PnL for /stats command
        let total_unrealized: f64 = views.iter().filter_map(|v| v.unrealized()).sum();
        let total_cost: f64 = views.iter().map(|v| v.bet.cost).sum();
        let _ = portfolio
            .upsert_f64_pub("unrealized_pnl", total_unrealized)
            .await;
        let _ = portfolio.upsert_f64_pub("open_exposure", total_cost).await;
        metrics::record_unrealized_pnl(total_unrealized);
    }

    metrics::record_housekeeping();
    metrics::record_open_bets(open_bets.len() as u64);
    tracing::info!(open_bets = open_bets.len(), "Housekeeping cycle complete");
    Ok(())
}

fn bet_roi(pnl: f64, cost: f64, entry_fee: f64) -> f64 {
    let total_invested = cost + entry_fee;
    if total_invested > 0.0 {
        pnl / total_invested * 100.0
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // fee_pct used by resolve_bet
    const FEE_PCT: f64 = 0.02;

    fn resolve_pnl(shares: f64, cost: f64, entry_fee: f64, won: bool) -> f64 {
        let gross = if won { shares } else { 0.0 };
        let exit_fee = gross * FEE_PCT;
        gross - exit_fee - cost - entry_fee
    }

    #[test]
    fn test_loss_roi_never_exceeds_100_pct() {
        // Stake €6.11, entry fee €0.12 (2%), 15.6 shares — reproduces the reported bug
        let cost = 6.11;
        let entry_fee = cost * FEE_PCT;
        let shares = 15.6;
        let pnl = resolve_pnl(shares, cost, entry_fee, false);

        // PnL on a loss = -(cost + entry_fee)
        assert!((pnl - (-(cost + entry_fee))).abs() < 0.001);

        let roi = bet_roi(pnl, cost, entry_fee);
        // Must be exactly -100%, not -102%
        assert!((roi - (-100.0)).abs() < 0.01, "roi was {roi:.2}%");
    }

    #[test]
    fn test_old_formula_would_have_been_wrong() {
        let cost = 6.11;
        let entry_fee = cost * FEE_PCT;
        let pnl = -(cost + entry_fee);

        // The old denominator was just `cost`, giving < -100%
        let old_roi = pnl / cost * 100.0;
        assert!(
            old_roi < -100.0,
            "old formula should exceed -100%: {old_roi:.2}%"
        );

        // The fixed denominator gives exactly -100%
        let new_roi = bet_roi(pnl, cost, entry_fee);
        assert!((new_roi - (-100.0)).abs() < 0.01);
    }

    #[test]
    fn test_win_roi_positive() {
        let cost = 10.0;
        let entry_fee = cost * FEE_PCT;
        let shares = 20.0; // bought at 0.5, resolves at 1.0
        let pnl = resolve_pnl(shares, cost, entry_fee, true);

        assert!(pnl > 0.0);
        let roi = bet_roi(pnl, cost, entry_fee);
        assert!(roi > 0.0);
        // gross = 20, exit_fee = 0.4, net = 19.6, pnl = 19.6 - 10 - 0.2 = 9.4
        // roi = 9.4 / 10.2 * 100 ≈ 92.2%
        assert!((roi - 92.16).abs() < 0.1, "roi was {roi:.2}%");
    }

    #[test]
    fn test_roi_zero_when_no_investment() {
        assert_eq!(bet_roi(-5.0, 0.0, 0.0), 0.0);
    }
}
