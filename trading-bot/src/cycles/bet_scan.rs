use anyhow::Result;
use std::collections::HashSet;
use std::sync::atomic::Ordering;
use std::time::Duration;

use crate::execution::{BetExecutor, PendingBet};
use crate::state::AppState;
use polymarket_common::format;
use polymarket_common::metrics;
use polymarket_common::storage::portfolio::BetSide;

pub async fn bet_scan_cycle(state: &AppState, seen_headlines: &mut HashSet<String>) -> Result<()> {
    let portfolio = state.portfolio.as_ref();
    let scanner = &state.scanner;
    let stats = &state.stats;
    let strategies = state.strategies.as_slice();
    portfolio.reset_daily_if_needed().await?;
    for s in strategies {
        portfolio.reset_strategy_daily_if_needed(&s.name).await?;
    }

    let bankroll = portfolio.bankroll().await?;
    tracing::info!(
        bankroll = format_args!("€{bankroll:.2}"),
        "Starting bet scan..."
    );

    let skip = super::scan_skip_set(portfolio).await?;
    let past_bets = portfolio.learning_summary().await?;

    match scanner.scan(&skip, &past_bets, seen_headlines).await {
        Ok(result) => {
            stats.scans_completed.fetch_add(1, Ordering::Relaxed);
            stats
                .markets_scanned
                .fetch_add(result.markets_scanned as u64, Ordering::Relaxed);
            stats
                .news_total
                .fetch_add(result.news_total as u64, Ordering::Relaxed);
            stats
                .news_new
                .fetch_add(result.news_new as u64, Ordering::Relaxed);
            stats
                .signals_found
                .fetch_add(result.signals.len() as u64, Ordering::Relaxed);

            metrics::record_scan(
                result.markets_scanned as u64,
                result.news_total as u64,
                result.news_new as u64,
                result.signals.len() as u64,
            );

            let mut strategy_rejections: Vec<String> = Vec::new();
            // One bet per market — first accepting strategy wins
            let mut bet_market_ids: std::collections::HashSet<String> =
                std::collections::HashSet::new();

            // Phase 1: collect all candidates that pass every guard (strategy + kelly + bankroll)
            let exec = BetExecutor::new(state);
            let mut pending: Vec<PendingBet> = Vec::new();

            for signal in &result.signals {
                if bet_market_ids.contains(&signal.market_id) {
                    continue;
                }
                if let Some(pb) = exec.select(signal, &mut strategy_rejections).await? {
                    bet_market_ids.insert(signal.market_id.clone());
                    pending.push(pb);
                }
            }

            // Phase 2: LLM portfolio correlation check (single batch call)
            let candidates: Vec<(String, String, BetSide)> = pending
                .iter()
                .map(|pb| {
                    (
                        pb.signal.market_id.clone(),
                        pb.signal.question.clone(),
                        pb.signal.side,
                    )
                })
                .collect();
            let correlation_decisions =
                super::portfolio_correlation_check(scanner, portfolio, &candidates).await;

            // Phase 3: place surviving bets; log + notify rejected ones
            let mut bets_placed: Vec<String> = Vec::new();

            for (pb, decision) in pending.iter().zip(correlation_decisions.iter()) {
                let signal = pb.signal;
                let strat = pb.strat;

                if !decision.keep {
                    tracing::info!(
                        market = %signal.question,
                        side = %signal.side,
                        reason = %decision.reason,
                        "Correlation check rejected candidate"
                    );
                    if let Err(e) = portfolio
                        .save_correlation_blocked(
                            &signal.market_id,
                            &signal.question,
                            &signal.side,
                            &decision.reason,
                            signal.end_date.as_deref(),
                        )
                        .await
                    {
                        tracing::warn!(
                            err = format!("{e:#}"),
                            "Failed to persist correlation block"
                        );
                    }
                    let side_emoji = match signal.side {
                        BetSide::Yes => "🟢 YES",
                        BetSide::No => "🔴 NO",
                    };
                    state
                        .broadcaster
                        .notify_owner(&format!(
                            "🚫 *Correlation check blocked bet*\n\
                             {side} on _{question}_\n\
                             💬 _{reason}_",
                            side = side_emoji,
                            question = format::truncate(&signal.question, 60),
                            reason = decision.reason,
                        ))
                        .await;
                    continue;
                }

                match exec.place(pb).await {
                    Ok(placed) => {
                        bets_placed.push(format!(
                            "{} {} €{:.2}",
                            strat.label(),
                            format::truncate(&signal.question, 40),
                            pb.sizing.bet_amount,
                        ));

                        let news_section = if !signal.context.news_headlines.is_empty() {
                            let headlines: Vec<String> = signal
                                .context
                                .news_headlines
                                .iter()
                                .take(3)
                                .map(|h| format!("  • _{}_", format::truncate(h, 80)))
                                .collect();
                            format!("\n📰 *Triggered by:*\n{}\n", headlines.join("\n"))
                        } else {
                            String::new()
                        };

                        let side_emoji = match signal.side {
                            BetSide::Yes => "🟢 YES",
                            BetSide::No => "🔴 NO",
                        };
                        let msg = format!(
                            "{label} *{strat_name}*\n\
                             {signal_msg}\n\
                             {news}\n\
                             💸 *Bet: {side}*\n\
                             💵 Stake: `€{cost:.2}` ({shares:.1} shares @ `{price:.1}¢`)\n\
                             🏷 Fees: `€{fee:.2}` (slippage + trading)\n\
                             💰 Strategy bankroll: `€{bankroll:.2}`\n\
                             📊 Open bets: {open} | Strategy signals: {today}/{max}\n\
                             ✅ _Correlation: {corr_reason}_",
                            label = strat.label(),
                            strat_name = strat.name,
                            signal_msg = signal.to_telegram_message(),
                            news = news_section,
                            side = side_emoji,
                            cost = pb.sizing.bet_amount,
                            shares = pb.sizing.shares,
                            price = pb.sizing.slipped_price * 100.0,
                            fee = pb.sizing.fee,
                            bankroll = placed.strat_bankroll,
                            open = placed.open_count,
                            today = placed.strat_signals_today,
                            max = strat.max_signals_per_day,
                            corr_reason = decision.reason,
                        );
                        state.broadcaster.broadcast(&msg).await;

                        tokio::time::sleep(Duration::from_secs(1)).await;
                    }
                    Err(e) => {
                        tracing::error!(
                            strategy = %strat.name,
                            err = format!("{e:#}"),
                            "Failed to place bet"
                        );
                    }
                }
            }

            if !strategy_rejections.is_empty() || !bets_placed.is_empty() {
                tracing::info!(
                    signals = result.signals.len(),
                    bets = bets_placed.len(),
                    rejected = strategy_rejections.len(),
                    "Strategy filter summary"
                );
            }

            // Persist rejected signals to DB for analysis
            if let Err(e) = portfolio.save_rejected_signals(&result.rejections).await {
                tracing::warn!(err = format!("{e:#}"), "Failed to save rejected signals");
            }

            // Send scan cycle summary to Telegram
            if !bets_placed.is_empty() {
                // Source breakdown — show all sources including zeros
                let sources: String = result
                    .source_counts
                    .iter()
                    .map(|(name, count)| format!("{name}(`{count}`)"))
                    .collect::<Vec<_>>()
                    .join(" · ");

                let mut summary = format!(
                    "📡 {sources}\n\
                     📊 `{eligible}` markets, `{matched}` matched → `{assessed}` assessed\n\
                     🎯 `{bets}` bets placed, `{candidates}` candidates, `{gate_rej}` gate rejected",
                    eligible = result.markets_scanned,
                    matched = result.news_matched,
                    assessed = result.llm_assessed,
                    bets = bets_placed.len(),
                    candidates = result.signals.len(),
                    gate_rej = result.rejections.len(),
                );

                if !bets_placed.is_empty() {
                    summary.push_str("\n\n✅ *Bets placed:*");
                    for b in &bets_placed {
                        summary.push_str(&format!("\n  {b}"));
                    }
                }

                // Rejection details only logged, not sent to Telegram

                state.broadcaster.notify_owner(&summary).await;
            }
        }
        Err(e) => {
            tracing::error!(err = format!("{e:#}"), "Bet scan failed");
        }
    }

    let signals_today = portfolio.signals_sent_today().await?;
    let open_count = portfolio.open_bets().await?.len();
    tracing::info!(
        signals_today = signals_today,
        open_bets = open_count,
        "Bet scan complete"
    );
    Ok(())
}
