//! Shared bet card rendering and result stamps, used by both bots.

use super::html;
use super::keyboard::{Button, Keyboard};
use super::screen::Screen;
use crate::format::{source_icon, strategy_label, truncate};
use crate::storage::portfolio::{Bet, BetSide};
use crate::storage::postgres::ResolvedBet;

/// Collapse line breaks so a tag always opens and closes on one line.
fn one_line(s: &str) -> String {
    s.replace(['\r', '\n'], " ")
}

/// `+€12.40` / `−€8.00` (U+2212 for negatives), sign always shown.
pub fn money(v: f64) -> String {
    let abs = format!("{:.2}", v.abs());
    let sign = if v < 0.0 && abs != "0.00" { '−' } else { '+' };
    format!("{sign}€{abs}")
}

/// Result stamp for a resolved bet; `None` while the bet is open.
pub fn stamp(bet: &Bet) -> Option<String> {
    if !bet.resolved {
        return None;
    }
    let pnl = money(bet.pnl.unwrap_or(0.0));
    // `early_exit` appends `\nEarly exit: …` to the existing reasoning.
    if bet.reasoning.lines().any(|l| l.starts_with("Early exit")) {
        Some(format!("↩️ EXITED {pnl}"))
    } else if bet.won == Some(true) {
        Some(format!("✅ WON {pnl}"))
    } else {
        Some(format!("❌ LOST {pnl}"))
    }
}

fn closes_line(end_date: &str) -> Option<String> {
    let dt = chrono::DateTime::parse_from_rfc3339(end_date)
        .map(|d| d.with_timezone(&chrono::Utc))
        .or_else(|_| {
            chrono::NaiveDateTime::parse_from_str(end_date, "%Y-%m-%dT%H:%M:%SZ")
                .map(|n| n.and_utc())
        })
        .ok()?;
    Some(format!("closes {}", dt.format("%Y-%m-%d %H:%M UTC")))
}

/// Render a bet as a card. `route_prefix` is e.g. `v1:bet`; the toggle
/// buttons use `{route_prefix}:<id>:why` and `{route_prefix}:<id>`.
pub fn bet_card(bet: &Bet, expanded: bool, route_prefix: &str) -> Screen {
    let side = match bet.side {
        BetSide::Yes => "🟢 YES",
        BetSide::No => "🔴 NO",
    };
    let mut lines = vec![
        format!("{side} {}", html::b(&one_line(&bet.question))),
        format!(
            "Model {:.0}% vs market {:.0}¢ · edge +{:.1}%",
            bet.estimated_prob * 100.0,
            bet.entry_price * 100.0,
            bet.edge * 100.0
        ),
        format!(
            "Stake €{:.2} · {:.1} sh @ {:.1}¢",
            bet.cost,
            bet.shares,
            bet.slipped_price * 100.0
        ),
    ];

    let origin = match &bet.copy_ref {
        Some(c) => format!("👤 {}", html::escape(&one_line(&c.trader))),
        None => format!(
            "{} {} {}",
            source_icon(&bet.source),
            strategy_label(&bet.strategy),
            html::escape(&bet.strategy)
        ),
    };
    lines.push(origin);

    if let Some(c) = bet.end_date.as_deref().and_then(closes_line) {
        lines.push(html::escape(&c));
    }

    if expanded {
        lines.push(format!(
            "Confidence {:.0}% · Kelly {:.1}% · fee €{:.2}",
            bet.confidence * 100.0,
            bet.kelly_size * 100.0,
            bet.fee_paid
        ));
        // The appended `Early exit: …` line is its own bullet; other line
        // breaks inside the reasoning are collapsed.
        let (exit_lines, rest): (Vec<&str>, Vec<&str>) = bet
            .reasoning
            .lines()
            .partition(|l| l.starts_with("Early exit"));
        let bullets: Vec<String> = rest
            .join("\n")
            .split(" | ")
            .map(|p| one_line(p).trim().to_string())
            .chain(exit_lines.iter().map(|l| l.trim().to_string()))
            .filter(|p| !p.is_empty())
            .map(|p| format!("• {}", html::escape(&p)))
            .collect();
        if !bullets.is_empty() {
            lines.push(String::new());
            lines.extend(bullets);
        }
        if let Some(ctx) = &bet.context {
            let heads: Vec<String> = ctx
                .news_headlines
                .iter()
                .take(3)
                .map(|h| format!("📰 {}", html::escape(&truncate(&one_line(h), 80))))
                .collect();
            if !heads.is_empty() {
                lines.push(String::new());
                lines.extend(heads);
            }
        }
    }

    if let Some(s) = stamp(bet) {
        lines.push(String::new());
        lines.push(html::b(&s));
    }

    let mut buttons = Vec::new();
    if !bet.url.is_empty() {
        buttons.push(Button::url("🔗 Polymarket", bet.url.clone()));
    }
    if expanded {
        buttons.push(Button::cb("▲ Less", format!("{route_prefix}:{}", bet.id)));
    } else {
        buttons.push(Button::cb(
            "🧠 Why?",
            format!("{route_prefix}:{}:why", bet.id),
        ));
    }

    Screen {
        text: lines.join("\n"),
        keyboard: Keyboard::new().row(buttons),
    }
}

/// Body of the resolution / early-exit message.
///
/// `exit_price == None` renders a resolution. `Some(p)` renders an early exit
/// and shows `p * 100` after the arrow; the old message displayed the raw
/// `current` YES price for both sides, so callers pass that same value.
/// `extra` is an already-HTML line (callers escape it): for exits it takes
/// the old Reason line's place, for resolutions it is appended at the end.
pub fn close_text(r: &ResolvedBet, exit_price: Option<f64>, extra: Option<&str>) -> String {
    let side = match r.side {
        BetSide::Yes => "🟢 YES",
        BetSide::No => "🔴 NO",
    };
    let strat_label = strategy_label(&r.strategy);
    let strat = html::escape(&r.strategy);
    let question = html::i(&one_line(&r.question));
    let footer = format!(
        "💰 Strategy bankroll: <code>€{:.2}</code>\n\
         📊 Strategy: {}W/{}L <code>€{:+.2}</code> | All: {}W/{}L <code>€{:+.2}</code>",
        r.bankroll,
        r.strat_wins,
        r.strat_losses,
        r.strat_pnl,
        r.total_wins,
        r.total_losses,
        r.total_pnl,
    );

    if let Some(now) = exit_price {
        let mut msg = format!(
            "🚨 <b>Early Exit</b> ({strat_label} {strat})\n\n\
             📋 {question}\n\
             🎲 Side: <b>{side}</b> — {:.1} shares @ <code>{:.1}¢</code> → <code>{:.1}¢</code>\n",
            r.shares,
            r.entry_price * 100.0,
            now * 100.0,
        );
        if let Some(e) = extra {
            msg.push_str(e);
            msg.push('\n');
        }
        msg.push_str(&format!("💵 PnL: <code>€{:+.2}</code>\n\n{footer}", r.pnl));
        return msg;
    }

    let invested = r.cost + r.entry_fee;
    let roi = if invested > 0.0 {
        r.pnl / invested * 100.0
    } else {
        0.0
    };
    let (emoji, label) = if r.won {
        ("✅", "WON")
    } else {
        ("❌", "LOST")
    };
    let mut msg = format!(
        "{emoji} <b>Bet {label}</b> ({strat_label} {strat})\n\n\
         📋 {question}\n\
         🎲 Side: <b>{side}</b> — {:.1} shares @ <code>{:.1}¢</code>\n\
         {} Edge: <code>+{:.1}%</code> | Conf: <code>{:.0}%</code>\n\
         💵 Stake: <code>€{:.2}</code> → PnL: <code>€{:+.2}</code> ({:+.0}%)\n\n{footer}",
        r.shares,
        r.entry_price * 100.0,
        source_icon(&r.source),
        r.edge * 100.0,
        r.confidence * 100.0,
        r.cost,
        r.pnl,
        roi,
    );
    if let Some(e) = extra {
        msg.push('\n');
        msg.push_str(e);
    }
    msg
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::portfolio::{BetContext, CopyRef};

    fn bet() -> Bet {
        Bet {
            id: 5,
            market_id: "m".into(),
            question: "Will it rain?".into(),
            side: BetSide::Yes,
            entry_price: 0.40,
            slipped_price: 0.41,
            shares: 10.0,
            cost: 4.1,
            fee_paid: 0.05,
            estimated_prob: 0.55,
            confidence: 0.7,
            edge: 0.15,
            kelly_size: 0.05,
            reasoning: "a | b".into(),
            end_date: Some("2026-12-31T12:30:00Z".into()),
            context: None,
            strategy: "balanced".into(),
            source: "xgboost".into(),
            url: "https://polymarket.com/e/x".into(),
            event_slug: None,
            placed_at: chrono::Utc::now(),
            resolved: false,
            won: None,
            pnl: None,
            resolved_at: None,
            copy_ref: None,
        }
    }

    fn resolved(question: &str) -> ResolvedBet {
        ResolvedBet {
            bet_id: 1,
            question: question.into(),
            side: BetSide::No,
            won: true,
            entry_price: 0.4,
            cost: 4.0,
            entry_fee: 0.0,
            shares: 10.0,
            edge: 0.1,
            confidence: 0.6,
            pnl: 6.0,
            bankroll: 100.0,
            total_wins: 3,
            total_losses: 1,
            total_pnl: 9.0,
            strat_wins: 2,
            strat_losses: 1,
            strat_pnl: 5.0,
            strategy: "aggressive".into(),
            source: "xgboost".into(),
            market_id: "m".into(),
        }
    }

    fn cb_data(s: &Screen) -> Vec<(String, String)> {
        s.keyboard
            .rows
            .iter()
            .flatten()
            .filter_map(|b| match b {
                Button::Callback { text, data } => Some((text.clone(), data.clone())),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn stamps() {
        let mut b = bet();
        assert_eq!(stamp(&b), None);
        b.resolved = true;
        b.won = Some(true);
        b.pnl = Some(12.4);
        assert_eq!(stamp(&b).unwrap(), "✅ WON +€12.40");
        b.won = Some(false);
        b.pnl = Some(-8.0);
        assert_eq!(stamp(&b).unwrap(), "❌ LOST −€8.00");
        b.reasoning = "Early exit: stop loss".into();
        b.pnl = Some(3.0);
        assert_eq!(stamp(&b).unwrap(), "↩️ EXITED +€3.00");
    }

    #[test]
    fn appended_early_exit_line_stamps_exited_and_gets_own_bullet() {
        let mut b = bet();
        b.resolved = true;
        b.won = Some(false);
        b.pnl = Some(-1.5);
        b.reasoning = "a | b\nEarly exit: stop loss".into();
        assert_eq!(stamp(&b).unwrap(), "↩️ EXITED −€1.50");
        let t = bet_card(&b, true, "v1:bet").text;
        assert!(t.contains("• a\n• b\n• Early exit: stop loss"), "{t}");
    }

    #[test]
    fn card_escapes_question() {
        let mut b = bet();
        b.question = "A<B".into();
        assert!(bet_card(&b, false, "v1:bet").text.contains("A&lt;B"));
    }

    #[test]
    fn card_keyboard_toggle_and_url() {
        let b = bet();
        let c = bet_card(&b, false, "v1:bet");
        assert!(cb_data(&c).contains(&("🧠 Why?".into(), "v1:bet:5:why".into())));
        let e = bet_card(&b, true, "v1:bet");
        assert!(cb_data(&e).contains(&("▲ Less".into(), "v1:bet:5".into())));
        assert!(
            c.keyboard
                .rows
                .iter()
                .flatten()
                .any(|b| matches!(b, Button::Url { .. }))
        );
        let mut nb = bet();
        nb.url = String::new();
        assert!(
            !bet_card(&nb, false, "v1:bet")
                .keyboard
                .rows
                .iter()
                .flatten()
                .any(|b| matches!(b, Button::Url { .. }))
        );
    }

    #[test]
    fn resolved_card_has_stamp() {
        let mut b = bet();
        b.resolved = true;
        b.won = Some(true);
        b.pnl = Some(12.4);
        assert!(
            bet_card(&b, false, "v1:bet")
                .text
                .contains("✅ WON +€12.40")
        );
    }

    #[test]
    fn compact_card_content() {
        let t = bet_card(&bet(), false, "v1:bet").text;
        assert!(t.contains("🟢 YES <b>Will it rain?</b>"));
        assert!(t.contains("Model 55% vs market 40¢ · edge +15.0%"));
        assert!(t.contains("Stake €4.10 · 10.0 sh @ 41.0¢"));
        assert!(t.contains("closes 2026-12-31 12:30 UTC"));
        assert!(!t.contains("Kelly"));
    }

    #[test]
    fn copy_card_shows_trader() {
        let mut b = bet();
        b.copy_ref = Some(CopyRef {
            trader: "al<ice>".into(),
            wallet: "0x1".into(),
            price: 0.4,
            size_usd: 10.0,
        });
        assert!(
            bet_card(&b, false, "v1:bet")
                .text
                .contains("👤 al&lt;ice&gt;")
        );
    }

    #[test]
    fn expanded_has_bullets_and_headlines() {
        let mut b = bet();
        b.reasoning = "first <x>\nline | second".into();
        b.context = Some(BetContext {
            btc_price: 0.0,
            eth_price: 0.0,
            sol_price: 0.0,
            btc_24h_change: 0.0,
            btc_funding_rate: 0.0,
            btc_open_interest: 0.0,
            fear_greed: String::new(),
            book_depth: 0.0,
            news_headlines: vec![
                "h1 & co".into(),
                "h2".into(),
                "h3".into(),
                "h4".into(),
                "x".repeat(200),
            ],
        });
        let t = bet_card(&b, true, "v1:bet").text;
        assert!(t.contains("• first &lt;x&gt; line"));
        assert!(t.contains("• second"));
        assert!(t.contains("h1 &amp; co"));
        assert!(!t.contains("h4"));
        assert!(t.contains("Kelly 5.0%"));
    }

    #[test]
    fn close_text_variants() {
        let r = resolved("A<B\nC");
        let won = close_text(&r, None, None);
        assert!(won.contains("<b>Bet WON</b>"));
        assert!(won.contains("<i>A&lt;B C</i>"));
        let mut l = resolved("q");
        l.won = false;
        l.pnl = -4.0;
        assert!(close_text(&l, None, None).contains("<b>Bet LOST</b>"));
        let res = close_text(&r, None, Some("tail"));
        assert!(res.ends_with("\ntail"));
    }

    #[test]
    fn early_exit_close_text_layout() {
        let r = resolved("q");
        let ex = close_text(&r, Some(0.55), Some("💡 Reason: stop"));
        assert!(ex.contains("<b>Early Exit</b>"));
        assert!(ex.contains("10.0 shares @ <code>40.0¢</code> → <code>55.0¢</code>"));
        assert!(ex.contains(
            "→ <code>55.0¢</code>\n💡 Reason: stop\n💵 PnL: <code>€+6.00</code>\n\n💰 Strategy bankroll"
        ));
        assert!(!ex.contains("Edge"));
        assert!(!ex.contains("Stake"));
    }

    #[test]
    fn money_negative_zero() {
        assert_eq!(money(-0.004), "+€0.00");
        assert_eq!(money(-8.0), "−€8.00");
    }

    #[test]
    fn resolved_card_keeps_url_and_toggle() {
        let mut b = bet();
        b.resolved = true;
        b.won = Some(true);
        b.pnl = Some(1.0);
        let c = bet_card(&b, false, "v1:bet");
        assert!(
            c.keyboard
                .rows
                .iter()
                .flatten()
                .any(|x| matches!(x, Button::Url { .. }))
        );
        assert!(cb_data(&c).contains(&("🧠 Why?".into(), "v1:bet:5:why".into())));
        let e = bet_card(&b, true, "v1:bet");
        assert!(cb_data(&e).contains(&("▲ Less".into(), "v1:bet:5".into())));
    }
}
