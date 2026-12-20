//! Daily top-traders digest (advisory).
//!
//! Once per day, at a configured UTC hour, broadcasts the month's top traders
//! to all subscribers as *suggestions* to consider copying. This never follows
//! anyone automatically — the reader chooses who to `/follow`.

use std::collections::HashSet;

use anyhow::Result;
use chrono::{Timelike, Utc};
use polymarket_common::telegram::keyboard::{Button, Keyboard};
use polymarket_common::telegram::screen::{Screen, Viewer};

use crate::scanner::copy_trader::{
    LeaderboardDisplay, fetch_leaderboard, format_top_traders_digest,
};
use crate::state::AppState;
use crate::telegram::routes::{Origin, Route};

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

/// Per-viewer digest keyboard: one row per suggested trader. The owner gets a
/// `✅ Follow` button for traders not yet followed; everyone else (and the
/// owner for already-followed traders) gets a `👤` profile button.
/// Labels are plain text (Telegram does not parse HTML in button text).
pub fn digest_keyboard(
    entries: &[LeaderboardDisplay],
    followed: &HashSet<String>,
    viewer: &Viewer,
) -> Keyboard {
    let mut kb = Keyboard::new();
    for e in entries {
        let is_followed = followed.contains(&e.wallet);
        let button = if viewer.is_owner && !is_followed {
            Button::cb(
                format!("✅ Follow {}", e.name),
                Route::Follow {
                    wallet: e.wallet.clone(),
                    from: Origin::Digest,
                }
                .to_data(),
            )
        } else {
            Button::cb(
                format!("👤 {}", e.name),
                Route::Trader {
                    wallet: e.wallet.clone(),
                    from: Origin::Digest,
                }
                .to_data(),
            )
        };
        kb = kb.row(vec![button]);
    }
    kb
}

/// The digest for one viewer: the first `top_n` of `entries`.
pub fn digest_screen(
    entries: &[LeaderboardDisplay],
    top_n: usize,
    followed: &HashSet<String>,
    viewer: &Viewer,
) -> Screen {
    let top = &entries[..top_n.min(entries.len())];
    Screen {
        text: format_top_traders_digest(entries, top_n),
        keyboard: digest_keyboard(top, followed, viewer),
        footer: true,
    }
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
    let http = &state.http;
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

    match fetch_leaderboard(http, "MONTH").await {
        Ok(entries) => {
            let followed: HashSet<String> = portfolio
                .get_active_traders()
                .await
                .unwrap_or_else(|e| {
                    tracing::warn!(
                        err = format!("{e:#}"),
                        "Digest: failed to load followed traders"
                    );
                    Vec::new()
                })
                .into_iter()
                .map(|t| t.proxy_wallet)
                .collect();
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
                    digest_screen(&entries, cfg.digest_top_n, &followed, viewer)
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

    fn entry(rank: usize, name: &str, wallet: &str) -> LeaderboardDisplay {
        LeaderboardDisplay {
            rank,
            name: name.into(),
            pnl: 1.0,
            volume: 2.0,
            wallet: wallet.into(),
        }
    }

    const W1: &str = "0x1111111111111111111111111111111111111111";
    const W2: &str = "0x2222222222222222222222222222222222222222";

    fn viewer(is_owner: bool) -> Viewer {
        Viewer {
            chat_id: "1".into(),
            is_owner,
        }
    }

    fn data_of(kb: &Keyboard) -> Vec<(String, String)> {
        kb.rows
            .iter()
            .flatten()
            .map(|b| match b {
                Button::Callback { text, data } => (text.clone(), data.clone()),
                Button::Url { .. } => panic!("unexpected url button"),
            })
            .collect()
    }

    #[test]
    fn digest_owner_unfollowed_gets_follow() {
        let es = [entry(1, "alice", W1)];
        let kb = digest_keyboard(&es, &HashSet::new(), &viewer(true));
        assert_eq!(
            data_of(&kb),
            vec![("✅ Follow alice".to_string(), format!("v1:fo:{W1}:g"))]
        );
    }

    #[test]
    fn digest_owner_followed_gets_profile() {
        let es = [entry(1, "alice", W1), entry(2, "bob", W2)];
        let followed: HashSet<String> = [W1.to_string()].into();
        let kb = digest_keyboard(&es, &followed, &viewer(true));
        assert_eq!(
            data_of(&kb),
            vec![
                ("👤 alice".to_string(), format!("v1:tr:{W1}:g")),
                ("✅ Follow bob".to_string(), format!("v1:fo:{W2}:g")),
            ]
        );
        assert_eq!(kb.rows.len(), 2);
    }

    #[test]
    fn digest_non_owner_only_profile_buttons() {
        let es = [entry(1, "alice", W1), entry(2, "bob", W2)];
        let kb = digest_keyboard(&es, &HashSet::new(), &viewer(false));
        let d = data_of(&kb);
        assert_eq!(d.len(), 2);
        assert!(d.iter().all(|(_, data)| data.starts_with("v1:tr:")));
        assert!(d.iter().all(|(t, _)| t.starts_with("👤 ")));
    }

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
