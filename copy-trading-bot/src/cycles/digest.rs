//! Daily top-traders digest (advisory).
//!
//! Once per day, at a configured UTC hour, broadcasts the month's top traders
//! to all subscribers as *suggestions* to consider copying. This never follows
//! anyone automatically; the owner decides on the trader card.

use anyhow::Result;
use chrono::{Timelike, Utc};

use crate::state::AppState;
use crate::telegram::screens::{digest_screen, digest_top};

const LAST_DIGEST_KEY: &str = "last_digest_date";

/// Pure decision: send only if the digest hasn't already gone out today AND the
/// clock has reached the configured hour.
pub fn should_send_digest(
    last: Option<&str>,
    today: &str,
    current_hour: u32,
    digest_hour: u32,
) -> bool {
    last != Some(today) && current_hour >= digest_hour
}

/// Whether the daily digest actually went out on this tick.
#[derive(Debug, PartialEq, Eq)]
pub enum DigestOutcome {
    Sent,
    Skipped,
}

/// Send the daily digest if due. Best-effort: a fetch failure is logged and
/// retried on the next tick (the date marker is only written on success).
/// Returns whether it sent so callers/tests can tell.
pub async fn maybe_send_daily_digest(state: &AppState) -> Result<DigestOutcome> {
    let portfolio = state.portfolio.as_ref();
    let cfg = state.cfg.as_ref();
    if !cfg.digest_enabled {
        return Ok(DigestOutcome::Skipped);
    }

    let now = Utc::now();
    let today = now.format("%Y-%m-%d").to_string();
    let last = portfolio.get_text_pub(LAST_DIGEST_KEY).await?;
    let last_opt = if last.is_empty() {
        None
    } else {
        Some(last.as_str())
    };

    if !should_send_digest(last_opt, &today, now.hour(), cfg.digest_hour_utc) {
        return Ok(DigestOutcome::Skipped);
    }

    match digest_top(state).await {
        Ok(top) if top.is_empty() => {
            tracing::warn!("Digest leaderboard is empty; will retry next tick");
            Ok(DigestOutcome::Skipped)
        }
        Ok(top) => {
            let owner_card = digest_screen(state, &top, 0, true).await?;
            let subscriber_card = digest_screen(state, &top, 0, false).await?;
            let subs = portfolio
                .telegram_subscribers(state.notifier.bot_kind())
                .await
                .unwrap_or_else(|e| {
                    tracing::warn!(err = format!("{e:#}"), "Digest: failed to load subscribers");
                    Vec::new()
                });
            let resp = state
                .notifier
                .broadcast_card(&subs, |viewer| {
                    if viewer.is_owner {
                        owner_card.clone()
                    } else {
                        subscriber_card.clone()
                    }
                })
                .await;
            if !resp.failed.is_empty() {
                let _ = state.fail_tx.send(resp.failed);
            }
            portfolio.upsert_text_pub(LAST_DIGEST_KEY, &today).await?;
            tracing::info!(top_n = cfg.digest_top_n, "Sent daily top-traders digest");
            Ok(DigestOutcome::Sent)
        }
        Err(e) => {
            tracing::warn!(
                err = format!("{e:#}"),
                "Digest leaderboard fetch failed; will retry next tick"
            );
            Ok(DigestOutcome::Skipped)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_waits_for_hour() {
        // never sent, but before the configured hour
        assert!(!should_send_digest(None, "2026-08-23", 8, 9));
    }

    #[test]
    fn test_sends_when_hour_reached_and_not_sent_today() {
        assert!(should_send_digest(None, "2026-08-23", 9, 9));
        assert!(should_send_digest(Some("2026-08-22"), "2026-08-23", 10, 9));
    }

    #[test]
    fn test_skips_when_already_sent_today() {
        assert!(!should_send_digest(Some("2026-08-23"), "2026-08-23", 12, 9));
    }
}
