use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::{RwLock, mpsc};

use crate::config::AppConfig;
use crate::format;
use crate::live::prune_unreachable;
use crate::metrics;
use crate::scanner::live::LiveScanner;
use crate::scanner::ws::ActivityAlert;
use crate::storage::portfolio::{BetSide, NewBet};
use crate::storage::postgres::PgPortfolio;
use crate::strategy::StrategyProfile;
use crate::telegram::notifier::TelegramNotifier;
use crate::telegram::routes::Route;
use polymarket_common::telegram::keyboard::{Button, Keyboard};
use polymarket_common::telegram::screen::Screen;
use polymarket_common::telegram::{delivery, html};

pub async fn alert_loop(
    mut alert_rx: mpsc::Receiver<ActivityAlert>,
    scanner: Arc<LiveScanner>,
    portfolio: Arc<PgPortfolio>,
    notifier: Arc<TelegramNotifier>,
    strategies: Arc<Vec<StrategyProfile>>,
    cfg: Arc<AppConfig>,
    token_map: Arc<RwLock<HashMap<String, String>>>,
) {
    // Throttle: don't re-assess same market within 15 minutes
    let mut last_assessed: HashMap<String, std::time::Instant> = HashMap::new();
    // Global WS cooldown: max 1 WS-triggered bet per 10 minutes
    let mut last_ws_bet = std::time::Instant::now() - Duration::from_secs(600);
    // Max WS bets per day
    let mut ws_bets_today: usize = 0;
    let mut ws_bets_date = chrono::Utc::now().format("%Y-%m-%d").to_string();
    const MAX_WS_BETS_PER_DAY: usize = 3;
    // Cooldown for open-bet price move notifications (1h per market)
    let mut last_price_alert: HashMap<String, std::time::Instant> = HashMap::new();

    while let Some(alert) = alert_rx.recv().await {
        // Reset daily counter
        let today = chrono::Utc::now().format("%Y-%m-%d").to_string();
        if today != ws_bets_date {
            ws_bets_today = 0;
            ws_bets_date = today;
        }
        if ws_bets_today >= MAX_WS_BETS_PER_DAY {
            continue;
        }

        let map = token_map.read().await;
        let market_id = match map.get(&alert.asset_id) {
            Some(id) => id.clone(),
            None => continue,
        };
        drop(map);

        // Per-market throttle: 15 minutes
        let now = std::time::Instant::now();
        if let Some(last) = last_assessed.get(&market_id)
            && now.duration_since(*last) < Duration::from_secs(900)
        {
            continue;
        }
        // Global cooldown: 10 minutes between any WS bets
        if now.duration_since(last_ws_bet) < Duration::from_secs(600) {
            continue;
        }
        last_assessed.insert(market_id.clone(), now);

        // If we already have an open bet, notify about the move but don't bet again
        let open_bets = portfolio.open_bets().await.unwrap_or_default();
        let open_bet = open_bets.iter().find(|b| b.market_id == market_id);
        if let Some(bet) = open_bet {
            let delta_pct = (alert.price - alert.prev_price) * 100.0;
            // Only alert on 5%+ moves with 1h cooldown per market
            if delta_pct.abs() < 5.0 {
                continue;
            }
            if let Some(last) = last_price_alert.get(&market_id)
                && now.duration_since(*last) < Duration::from_secs(3600)
            {
                continue;
            }
            last_price_alert.insert(market_id.clone(), now);

            let trade_info = alert
                .trade_size
                .map(|s| format!(" | Trade: <code>${s:.0}</code>"))
                .unwrap_or_default();
            let arrow = if delta_pct > 0.0 { "📈" } else { "📉" };
            let q = html::i(&format::truncate(&bet.question, 50));
            let msg = format!(
                "{arrow} <b>Price Move</b> on open bet\n\n\
                 📋 {q}\n\
                 💰 <code>{prev:.1}¢</code> → <code>{now:.1}¢</code> ({delta:+.1}%){trade}",
                prev = alert.prev_price * 100.0,
                now = alert.price * 100.0,
                delta = delta_pct,
                trade = trade_info,
            );
            let mut buttons = Vec::new();
            if !bet.url.is_empty() {
                buttons.push(Button::url("🔗 Polymarket", bet.url.clone()));
            }
            buttons.push(Button::cb(
                "🎯 Bet card",
                Route::Bet {
                    id: bet.id,
                    expanded: false,
                    alert: false,
                }
                .to_data(),
            ));
            let screen = Screen {
                text: msg,
                keyboard: Keyboard::new().row(buttons),
                footer: true,
            };
            if let Err(e) = notifier
                .send_card(notifier.owner_chat_id(), &screen, None)
                .await
            {
                tracing::warn!(err = %e, "Price-move alert failed");
            }
            continue;
        }

        tracing::info!(
            market_id = &market_id[..16.min(market_id.len())],
            price = format_args!("{:.1}%", alert.price * 100.0),
            delta = format_args!("{:+.1}%", (alert.price - alert.prev_price) * 100.0),
            "WS alert → assessing market"
        );

        // Fail closed: without the skip set we can't rule out held events.
        let skip = match super::ws_skip_set(&portfolio).await {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!(
                    err = format!("{e:#}"),
                    "WS skip set unavailable, skipping alert"
                );
                continue;
            }
        };

        match scanner.assess_alert(&market_id, alert.price, &skip).await {
            Ok(Some(signal)) => {
                metrics::record_ws_alert(true);
                tracing::info!(
                    market = %signal.question,
                    side = %signal.side,
                    edge = format_args!("+{:.1}%", signal.edge * 100.0),
                    "WS-triggered signal found"
                );

                // LLM portfolio correlation check
                let corr_candidates = vec![(
                    signal.market_id.clone(),
                    signal.question.clone(),
                    signal.side,
                )];
                let corr_decisions =
                    super::portfolio_correlation_check(&scanner, &portfolio, &corr_candidates)
                        .await;
                let correlation = corr_decisions.first().map_or("", |d| d.reason.as_str());
                if let Some(decision) = corr_decisions.first()
                    && !decision.keep
                {
                    tracing::info!(
                        market = %signal.question,
                        reason = %decision.reason,
                        "WS signal blocked by correlation check"
                    );
                    let side_emoji = match signal.side {
                        BetSide::Yes => "🟢 YES",
                        BetSide::No => "🔴 NO",
                    };
                    let msg = format!(
                        "🚫 <b>WS Correlation check blocked bet</b>\n\
                             {side} on {question}\n\
                             💬 {reason}",
                        side = side_emoji,
                        question = html::i(&format::truncate(&signal.question, 60)),
                        reason = html::i(&decision.reason),
                    );
                    let _ = notifier.send(&msg).await;
                    continue;
                }

                // Process through strategies — only first matching strategy bets
                for strat in strategies.iter() {
                    match portfolio.is_strategy_paused(&strat.name).await {
                        Ok(true) => {
                            tracing::info!(strategy = %strat.name, "Strategy paused, skipping WS bet");
                            continue;
                        }
                        Ok(false) => {}
                        Err(e) => {
                            tracing::warn!(
                                err = format!("{e:#}"),
                                strategy = %strat.name,
                                "Pause check failed, skipping strategy for this alert"
                            );
                            continue;
                        }
                    }
                    let sent = portfolio
                        .strategy_signals_today(&strat.name)
                        .await
                        .unwrap_or(0);
                    if sent >= strat.max_signals_per_day {
                        continue;
                    }

                    let accepted = match strat.evaluate(&signal) {
                        Some(a) => a,
                        None => continue,
                    };

                    let strat_bankroll = portfolio
                        .strategy_bankroll(&strat.name)
                        .await
                        .unwrap_or(0.0);
                    let raw_bet = strat_bankroll * accepted.kelly_size;
                    if raw_bet < strat.min_bet {
                        continue;
                    }

                    let slipped_price = (signal.current_price * (1.0 + cfg.slippage_pct)).min(0.99);
                    let shares = raw_bet / slipped_price;
                    let fee = raw_bet * cfg.fee_pct;
                    let total_cost = raw_bet + fee;
                    if total_cost > strat_bankroll {
                        continue;
                    }

                    let source_str = signal.source.as_str();
                    let new_bet = NewBet {
                        market_id: signal.market_id.clone(),
                        question: signal.question.clone(),
                        side: signal.side,
                        entry_price: signal.current_price,
                        slipped_price,
                        shares,
                        cost: raw_bet,
                        fee,
                        estimated_prob: signal.estimated_prob,
                        confidence: signal.confidence,
                        edge: signal.edge,
                        kelly_size: accepted.kelly_size,
                        reasoning: signal.reasoning.clone(),
                        end_date: signal.end_date.clone(),
                        context: Some(signal.bet_context(correlation, true)),
                        strategy: strat.name.clone(),
                        source: source_str.to_string(),
                        url: signal.polymarket_url.clone(),
                        event_slug: signal.event_slug.clone(),
                        features: signal.features.clone(),
                        copy_ref: None,
                        category: None,
                    };

                    // Log prediction for Brier score tracking
                    let _ = portfolio
                        .log_prediction(
                            &signal.market_id,
                            source_str,
                            signal.prior,
                            signal.estimated_prob,
                            signal.estimated_prob,
                            signal.confidence,
                            signal.edge,
                        )
                        .await;

                    match portfolio.place_bet(&new_bet).await {
                        Ok(bet_id) => {
                            last_ws_bet = std::time::Instant::now();
                            ws_bets_today += 1;
                            match delivery::broadcast_bet_alert(
                                &notifier,
                                &portfolio,
                                bet_id,
                                "bet_alert",
                                Some(strat.max_signals_per_day),
                                |_, _| None,
                            )
                            .await
                            {
                                Ok(failed) => {
                                    prune_unreachable(&notifier, &portfolio, &failed).await
                                }
                                Err(e) => tracing::warn!(
                                    err = format!("{e:#}"),
                                    bet_id,
                                    "WS bet alert delivery failed"
                                ),
                            }
                            break;
                        }
                        Err(e) => {
                            tracing::error!(
                                err = format!("{e:#}"),
                                "Failed to place WS-triggered bet"
                            );
                        }
                    }
                }
            }
            Ok(None) => {
                metrics::record_ws_alert(false);
                tracing::debug!(
                    market_id = &market_id[..16.min(market_id.len())],
                    "WS alert — no edge"
                );
            }
            Err(e) => {
                metrics::record_ws_alert(false);
                tracing::warn!(err = format!("{e:#}"), "WS alert assessment failed");
            }
        }
    }
}
