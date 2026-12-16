//! Alert-card delivery shared by both bots: send a bet card to everyone and
//! record the message ids, then on close stamp each recorded card in place
//! and reply with the result.

use anyhow::Result;

use super::cards::{bet_card, close_text};
use super::keyboard::{Button, Keyboard};
use super::notifier::{SendError, TelegramNotifier};
use super::screen::{Screen, Viewer};
use crate::storage::portfolio::Bet;
use crate::storage::postgres::{PgPortfolio, ResolvedBet};

/// Pair every recipient with its recorded card message id, if any.
/// Output follows `recipients` order.
pub fn plan_close(recipients: &[String], cards: &[(String, i64)]) -> Vec<(String, Option<i64>)> {
    recipients
        .iter()
        .map(|r| {
            let card = cards.iter().find(|(c, _)| c == r).map(|(_, m)| *m);
            (r.clone(), card)
        })
        .collect()
}

/// The stamped (resolved) card keeps only the link button: a closed card
/// has nothing left to expand.
fn stamped_card(bet: &Bet) -> Screen {
    let mut screen = bet_card(bet, false, true);
    for row in &mut screen.keyboard.rows {
        row.retain(|b| matches!(b, Button::Url { .. }));
    }
    screen.keyboard.rows.retain(|r| !r.is_empty());
    screen
}

/// 40 ms between API calls keeps mass sends at or under 25 msg/s.
async fn pace() {
    tokio::time::sleep(std::time::Duration::from_millis(40)).await;
}

/// Owner first, then subscribers, deduplicated.
fn recipients(owner: &str, subs: &[(String, Option<String>)]) -> Vec<String> {
    let mut out = vec![owner.to_string()];
    for (id, _) in subs {
        if !out.contains(id) {
            out.push(id.clone());
        }
    }
    out
}

/// Send the bet card for `bet_id` to the owner and subscribers, record the
/// delivered message ids under `(notifier.bot_kind(), kind, bet_id)`, and
/// return the chats that permanently failed (caller prunes them).
pub async fn broadcast_bet_alert(
    notifier: &TelegramNotifier,
    portfolio: &PgPortfolio,
    bet_id: i32,
    kind: &str,
    extra: impl Fn(&Bet, &Viewer) -> Option<Vec<Button>>,
) -> Result<Vec<String>> {
    let Some(bet) = portfolio.bet_by_id(bet_id).await? else {
        anyhow::bail!("bet {bet_id} not found for alert");
    };
    let bot = notifier.bot_kind().to_string();
    let subs = portfolio.telegram_subscribers(&bot).await?;
    let resp = notifier
        .broadcast_card(&subs, |viewer| {
            let mut screen = bet_card(&bet, false, true);
            if let Some(buttons) = extra(&bet, viewer) {
                screen.keyboard = std::mem::take(&mut screen.keyboard).row(buttons);
            }
            screen
        })
        .await;
    if let Err(e) = portfolio
        .record_cards(&bot, kind, bet_id, &resp.delivered)
        .await
    {
        tracing::warn!(
            err = format!("{e:#}"),
            bet_id,
            "Failed to record alert cards"
        );
    }
    Ok(resp.failed)
}

/// Announce a close. Recipients with a recorded `(bot, kind, r.bet_id)` card
/// get it edited (stamped) plus a reply with the result text; others get a
/// standalone result message. `gif` follows as a reply when `Some`.
/// Returns permanently failed subscriber chats (owner is never listed).
#[allow(clippy::too_many_arguments)]
pub async fn deliver_close(
    notifier: &TelegramNotifier,
    portfolio: &PgPortfolio,
    bot: &str,
    kind: &str,
    r: &ResolvedBet,
    exit_price: Option<f64>,
    extra: Option<&str>,
    gif: Option<&str>,
) -> Vec<String> {
    let bet_id = r.bet_id;
    let subs = portfolio
        .telegram_subscribers(bot)
        .await
        .unwrap_or_else(|e| {
            tracing::warn!(
                err = format!("{e:#}"),
                bet_id,
                "Failed to load subscribers for close"
            );
            Vec::new()
        });
    let cards = portfolio
        .cards_for(bot, kind, bet_id)
        .await
        .unwrap_or_else(|e| {
            tracing::warn!(
                err = format!("{e:#}"),
                bet_id,
                "Failed to load recorded cards"
            );
            Vec::new()
        });
    let bet = portfolio.bet_by_id(bet_id).await.unwrap_or_else(|e| {
        tracing::warn!(
            err = format!("{e:#}"),
            bet_id,
            "Failed to reload bet for stamping"
        );
        None
    });
    let stamped = bet.as_ref().map(stamped_card);
    let result = Screen {
        text: close_text(r, exit_price, extra),
        keyboard: Keyboard::new(),
    };

    let mut failed = Vec::new();
    let plan = plan_close(&recipients(notifier.owner_chat_id(), &subs), &cards);
    for (chat, card) in plan.iter() {
        let mut chat_failed = |e: &SendError| {
            if let SendError::Permanent(_) = e
                && !notifier.is_owner(chat)
            {
                failed.push(chat.clone());
            }
        };
        if let (Some(mid), Some(screen)) = (card, &stamped)
            && let Err(e) = notifier.edit_card(chat, *mid, screen).await
        {
            tracing::warn!(chat_id = %chat, err = %e, "Card stamp edit failed");
            pace().await;
        } else if card.is_some() && stamped.is_some() {
            pace().await;
        }
        if let Err(e) = notifier.send_card(chat, &result, *card).await {
            tracing::warn!(chat_id = %chat, err = %e, "Close message failed");
            chat_failed(&e);
            pace().await;
            continue;
        }
        pace().await;
        if let Some(url) = gif
            && let Err(e) = notifier.send_animation_reply(chat, url, *card).await
        {
            tracing::warn!(chat_id = %chat, err = format!("{e:#}"), "Victory GIF failed");
            pace().await;
        } else if gif.is_some() {
            pace().await;
        }
    }
    failed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_close_matches_cards_to_recipients() {
        let rec: Vec<String> = ["1", "2", "3"].iter().map(|s| s.to_string()).collect();
        let cards = vec![("1".to_string(), 10), ("3".to_string(), 30)];
        assert_eq!(
            plan_close(&rec, &cards),
            vec![
                ("1".to_string(), Some(10)),
                ("2".to_string(), None),
                ("3".to_string(), Some(30)),
            ]
        );
    }

    #[test]
    fn stamped_card_keeps_only_url_button() {
        let bet = Bet {
            id: 5,
            market_id: "m".into(),
            question: "q".into(),
            side: crate::storage::portfolio::BetSide::Yes,
            entry_price: 0.4,
            slipped_price: 0.41,
            shares: 10.0,
            cost: 4.1,
            fee_paid: 0.0,
            estimated_prob: 0.5,
            confidence: 0.5,
            edge: 0.1,
            kelly_size: 0.05,
            reasoning: String::new(),
            end_date: None,
            context: None,
            strategy: "balanced".into(),
            source: "xgboost".into(),
            url: "https://polymarket.com/e/x".into(),
            event_slug: None,
            placed_at: chrono::Utc::now(),
            resolved: true,
            won: Some(true),
            pnl: Some(1.0),
            resolved_at: None,
            copy_ref: None,
        };
        let s = stamped_card(&bet);
        let buttons: Vec<&Button> = s.keyboard.rows.iter().flatten().collect();
        assert_eq!(buttons.len(), 1);
        assert!(matches!(buttons[0], Button::Url { .. }));
        assert!(s.text.contains("WON"));
    }

    #[test]
    fn recipients_dedups_owner() {
        let subs = vec![("9".to_string(), None), ("1".to_string(), None)];
        assert_eq!(recipients("1", &subs), vec!["1", "9"]);
    }
}
