use anyhow::{Context, Result};
use std::time::Duration;

use crate::data::models::GammaMarket;
use crate::state::AppState;
use polymarket_common::telegram::delivery;

const GAMMA_API: &str = "https://gamma-api.polymarket.com";

pub async fn housekeeping_cycle(state: &AppState) -> Result<()> {
    let portfolio = state.portfolio.as_ref();
    let http = &state.http;
    let open_ids = portfolio.open_copy_bet_market_ids().await?;

    for market_id in &open_ids {
        tokio::time::sleep(Duration::from_millis(200)).await;
        match check_market_resolution(http, market_id).await {
            Ok(Some(yes_won)) => {
                if let Some(r) = portfolio.resolve_bet(market_id, yes_won).await? {
                    let result_label = if r.won { "WON" } else { "LOST" };
                    let failed = delivery::deliver_close(
                        &state.notifier,
                        portfolio,
                        state.notifier.bot_kind(),
                        "copy_alert",
                        &r,
                        None,
                        None,
                        None,
                    )
                    .await;
                    if !failed.is_empty() {
                        let _ = state.fail_tx.send(failed);
                    }
                    tracing::info!(
                        market = %market_id,
                        strategy = %r.strategy,
                        result = result_label,
                        pnl = format_args!("€{:+.2}", r.pnl),
                        bankroll = format_args!("€{:.2}", r.bankroll),
                        "Copy bet resolved"
                    );
                }
            }
            Ok(None) => {} // still open
            Err(e) => {
                tracing::warn!(market = %market_id, err = format!("{e:#}"), "Copy resolution check failed");
            }
        }
    }

    // Prune old card ids once per UTC day.
    let today = chrono::Utc::now().format("%Y-%m-%d").to_string();
    let last_prune = portfolio
        .get_text_pub("last_card_prune:copy")
        .await
        .unwrap_or_default();
    if last_prune != today {
        match portfolio.prune_cards(60).await {
            Ok(n) => {
                if n > 0 {
                    tracing::info!(removed = n, "Pruned old telegram card ids");
                }
                if let Err(e) = portfolio
                    .upsert_text_pub("last_card_prune:copy", &today)
                    .await
                {
                    tracing::warn!(err = format!("{e:#}"), "Failed to record card prune date");
                }
            }
            Err(e) => tracing::warn!(err = format!("{e:#}"), "Failed to prune card ids"),
        }
    }

    tracing::info!(
        open_copy_bets = open_ids.len(),
        "Copy housekeeping cycle complete"
    );
    Ok(())
}

async fn check_market_resolution(http: &reqwest::Client, market_id: &str) -> Result<Option<bool>> {
    let url = format!("{GAMMA_API}/markets/{market_id}");
    let resp = http.get(&url).send().await?;
    let text = resp.text().await?;
    let market: GammaMarket = serde_json::from_str(&text)
        .with_context(|| format!("failed to parse market {market_id}"))?;
    Ok(market.resolved_yes())
}
