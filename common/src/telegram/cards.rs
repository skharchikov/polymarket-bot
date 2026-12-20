//! Shared bet card rendering and result stamps, used by both bots.

use super::html;
use super::keyboard::{Button, Keyboard};
use super::screen::Screen;
use chrono::{DateTime, Datelike, Utc};

use crate::format::{OpenBetView, format_dollars, source_icon, strategy_label, truncate};
use crate::storage::portfolio::{Account, Bet, BetLive, BetSide, CopyRef, SignalMeta};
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

/// `⏰ Closes in 47h (21 Dec, 21:00 UTC)`; resolved bets get the date only.
fn closes_line(bet: &Bet, now: DateTime<Utc>) -> Option<String> {
    let end = parse_end_date(bet.end_date.as_deref()?)?;
    let fmt = if end.year() == now.year() {
        "%-d %b, %H:%M UTC"
    } else {
        "%-d %b %Y, %H:%M UTC"
    };
    let date = end.format(fmt);
    if bet.resolved {
        return Some(format!("⏰ Closing date {date}"));
    }
    let left = end - now;
    Some(if left <= chrono::Duration::zero() {
        format!("⏰ Closed {date}, waiting for the result")
    } else if left.num_hours() < 48 {
        format!("⏰ Closes in {}h ({date})", left.num_hours().max(1))
    } else {
        format!("⏰ Closes in {}d ({date})", left.num_days())
    })
}

fn parse_end_date(end_date: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(end_date)
        .map(|d| d.with_timezone(&Utc))
        .ok()
}

/// `$980` / `$17.3K` / `$1.2M`
fn dollars(v: f64) -> String {
    if v >= 1_000_000.0 {
        format!("${:.1}M", v / 1_000_000.0)
    } else if v >= 1_000.0 {
        format!("${:.1}K", v / 1_000.0)
    } else {
        format!("${v:.0}")
    }
}

fn side_dot(side: BetSide) -> &'static str {
    match side {
        BetSide::Yes => "🟢",
        BetSide::No => "🔴",
    }
}

/// The model writes its reasoning in YES terms; restate it for the side we bet
/// on. Text in any other shape is returned unchanged.
fn side_reasoning(bet: &Bet, text: &str) -> String {
    let parse = || {
        let rest = text
            .strip_prefix("ML: ")
            .or_else(|| text.strip_prefix("ML (WS trigger): "))?;
        let (model, rest) = rest.split_once("% (market ")?;
        let (market, tail) = rest.split_once('%')?;
        let side = |yes: &str| {
            let yes = yes.parse::<f64>().ok()? / 100.0;
            Some(bet.side.price_from_yes(yes) * 100.0)
        };
        Some(format!(
            "Model gives {} {:.1}%, market {:.1}%{}",
            bet.side,
            side(model)?,
            side(market)?,
            tail.strip_suffix(')')?
        ))
    };
    parse().unwrap_or_else(|| text.to_string())
}

/// Callback data of a bet card route: `v1:bet:<id>[:a][:why]`. `alert` marks
/// a pushed alert card, which has no list to go back to.
pub fn bet_route_data(id: i32, expanded: bool, alert: bool) -> String {
    let id = id.to_string();
    let mut parts = vec!["bet", id.as_str()];
    if alert {
        parts.push("a");
    }
    if expanded {
        parts.push("why");
    }
    super::callback::encode(&parts)
}

/// `quietharbor (#12, $884K)`, escaped; the standing is dropped when unknown.
fn trader_title(c: &CopyRef) -> String {
    let standing: Vec<String> = [c.rank.map(|r| format!("#{r}")), c.pnl.map(format_dollars)]
        .into_iter()
        .flatten()
        .collect();
    let name = html::escape(&one_line(c.name()));
    if standing.is_empty() {
        name
    } else {
        format!("{name} ({})", standing.join(", "))
    }
}

fn title_line(bet: &Bet, alert: bool) -> String {
    if let Some(c) = &bet.copy_ref {
        let who = trader_title(c);
        return if alert {
            format!("👥 New copy · {who}")
        } else {
            format!("👥 Copying {who}")
        };
    }
    let strategy = format!(
        "{} {}",
        strategy_label(&bet.strategy),
        html::escape(&bet.strategy)
    );
    let price_move = signal_meta(bet).is_some_and(|m| m.price_move);
    match (alert, price_move) {
        (false, _) => strategy,
        (true, false) => format!("🎯 New bet · {strategy}"),
        (true, true) => format!("⚡ New bet on a price move · {strategy}"),
    }
}

fn signal_meta(bet: &Bet) -> Option<&SignalMeta> {
    bet.context.as_ref()?.signal.as_ref()
}

/// The numbers behind the bet: the model's view, or the copied trade.
fn basis_lines(bet: &Bet) -> Vec<String> {
    if let Some(c) = &bet.copy_ref {
        return vec![format!(
            "👤 They bet {} at {:.1}¢",
            dollars(c.size_usd),
            c.price * 100.0
        )];
    }
    let model = match bet.source.as_str() {
        "xgboost" => "XGBoost",
        "llm_consensus" => "LLM",
        _ => "Model",
    };
    let mut lines = vec![
        format!(
            "{} {model} says {:.0}%, market {:.0}% · edge {:+.1}%",
            source_icon(&bet.source),
            bet.estimated_prob * 100.0,
            bet.entry_price * 100.0,
            bet.edge * 100.0
        ),
        format!(
            "🔒 Confidence {:.0}% · Kelly {:.1}%",
            bet.confidence * 100.0,
            bet.kelly_size * 100.0
        ),
    ];
    if let Some(m) = signal_meta(bet) {
        let articles = if m.news_count == 1 {
            "article"
        } else {
            "articles"
        };
        lines.push(format!(
            "💧 Volume {} · 📰 {} {articles}",
            dollars(m.volume),
            m.news_count
        ));
    }
    lines
}

fn account_line(a: &Account) -> String {
    match a {
        Account::Strategy {
            bankroll,
            open,
            signals_today,
            max_signals,
        } => {
            let limit = max_signals.map(|m| format!("/{m}")).unwrap_or_default();
            format!(
                "💰 Bankroll €{bankroll:.2} · {open} open · {signals_today}{limit} signals today"
            )
        }
        Account::Trader {
            wins,
            losses,
            pnl,
            bankroll,
        } => format!(
            "🤝 With us: {wins}W/{losses}L · {} · bankroll €{bankroll:.2}",
            money(*pnl)
        ),
    }
}

/// The `Why this bet` block, plus headlines.
fn why_lines(bet: &Bet) -> Vec<String> {
    // The appended `Early exit: …` line is its own bullet; other line breaks
    // inside the reasoning are collapsed.
    let (exit_lines, rest): (Vec<&str>, Vec<&str>) = bet
        .reasoning
        .lines()
        .partition(|l| l.starts_with("Early exit"));
    let mut points: Vec<String> = match &bet.copy_ref {
        Some(c) => vec![
            format!("Mirrors {}'s {} buy", one_line(c.name()), bet.side),
            format!(
                "Sized by Kelly: {:.1}% of this trader's bankroll",
                bet.kelly_size * 100.0
            ),
        ],
        None => rest
            .join("\n")
            .split(" | ")
            .map(|p| side_reasoning(bet, one_line(p).trim()))
            .collect(),
    };
    if let Some(m) = signal_meta(bet) {
        if m.likelihood_ratio > 0.0 {
            points.push(format!("Likelihood ratio {:.2}", m.likelihood_ratio));
        }
        if !m.correlation.is_empty() {
            points.push(format!("Correlation check: {}", one_line(&m.correlation)));
        }
    }
    points.push(format!("Fee €{:.2}", bet.fee_paid));
    points.extend(exit_lines.iter().map(|l| l.trim().to_string()));

    let mut lines = vec![String::new(), html::b("🧠 Why this bet")];
    lines.extend(
        points
            .iter()
            .filter(|p| !p.is_empty())
            .map(|p| format!("• {}", html::escape(p))),
    );
    let heads: Vec<String> = bet
        .context
        .iter()
        .flat_map(|c| c.news_headlines.iter().take(3))
        .map(|h| format!("📰 {}", html::escape(&truncate(&one_line(h), 80))))
        .collect();
    if !heads.is_empty() {
        lines.push(String::new());
        lines.extend(heads);
    }
    lines
}

/// Render a bet as a card. The Why?/Less toggle keeps the card's `alert`
/// context (see `bet_route_data`); a closed alert keeps only its link button.
pub fn bet_card(bet: &Bet, expanded: bool, alert: bool, live: &BetLive) -> Screen {
    let mut lines = Vec::new();
    if let Some(s) = stamp(bet) {
        lines.push(html::b(&s));
        lines.push(String::new());
    }
    lines.push(title_line(bet, alert));
    lines.push(format!(
        "{} {}  {}",
        side_dot(bet.side),
        bet.side,
        html::b(&one_line(&bet.question))
    ));
    lines.push(String::new());

    let mut stake = format!("💵 €{:.2} at {:.1}¢", bet.cost, bet.slipped_price * 100.0);
    if !bet.resolved {
        stake.push_str(&format!(" → wins {}", money(bet.win_pnl())));
    }
    lines.push(stake);
    if let (false, Some(yes)) = (bet.resolved, live.yes_price) {
        let cur = bet.side.price_from_yes(yes);
        let arrow = if cur >= bet.entry_price {
            "📈"
        } else {
            "📉"
        };
        let pnl = money(bet.shares * cur - bet.cost);
        lines.push(format!(
            "{arrow} Now {:.1}¢ · PnL <b>{pnl}</b>",
            cur * 100.0
        ));
    }
    lines.extend(basis_lines(bet));
    lines.extend(closes_line(bet, Utc::now()));
    if let (false, Some(a)) = (bet.resolved, &live.account) {
        lines.push(String::new());
        lines.push(account_line(a));
    }
    if expanded {
        lines.extend(why_lines(bet));
    }

    let mut buttons = Vec::new();
    if !bet.url.is_empty() {
        buttons.push(Button::url("🔗 Polymarket", bet.url.clone()));
    }
    if !(bet.resolved && alert) {
        let label = if expanded { "▲ Less" } else { "🧠 Why?" };
        buttons.push(Button::cb(label, bet_route_data(bet.id, !expanded, alert)));
    }
    let keyboard = if buttons.is_empty() {
        Keyboard::new()
    } else {
        Keyboard::new().row(buttons)
    };

    Screen {
        text: lines.join("\n"),
        keyboard,
        footer: alert,
    }
}

/// Unrealized `+€1.20 (+8%)` against `cost`.
fn pnl_with_pct(pnl: f64, cost: f64) -> String {
    let pct = if cost > 0.0 { pnl / cost * 100.0 } else { 0.0 };
    format!("<b>{}</b> ({pct:+.0}%)", money(pnl))
}

/// Count, money at risk and unrealized PnL for a set of open bets.
pub fn bets_totals(views: &[OpenBetView]) -> String {
    let at_risk: f64 = views.iter().map(|v| v.bet.cost).sum();
    let priced: Vec<(f64, f64)> = views
        .iter()
        .filter_map(|v| Some((v.unrealized()?, v.bet.cost)))
        .collect();
    let unrealized = if priced.is_empty() {
        "n/a".to_string()
    } else {
        let (pnl, cost) = priced
            .iter()
            .fold((0.0, 0.0), |(p, c), (dp, dc)| (p + dp, c + dc));
        pnl_with_pct(pnl, cost)
    };
    let missing = views.len() - priced.len();
    let note = if missing > 0 && !priced.is_empty() {
        format!(" · {missing} without a price")
    } else {
        String::new()
    };
    format!("💰 At risk €{at_risk:.2} · Unrealized {unrealized}{note}")
}

/// Numbered two-line entries; `first` is the number of the first one.
pub fn bet_entries(views: &[OpenBetView], first: usize) -> String {
    let entry = |(i, v): (usize, &OpenBetView)| {
        let b = v.bet;
        let who = match &b.copy_ref {
            Some(c) => html::escape(&one_line(c.name())),
            None => strategy_label(&b.strategy).to_string(),
        };
        let now = v
            .current_price()
            .map_or_else(|| "?".to_string(), |p| format!("{:.0}¢", p * 100.0));
        let pnl = v
            .unrealized()
            .map_or_else(|| "n/a".to_string(), |u| pnl_with_pct(u, b.cost));
        let left = b
            .end_date
            .as_deref()
            .and_then(parse_end_date)
            .map(|e| (e - Utc::now()).num_hours())
            .filter(|h| *h >= 0)
            .map(|h| {
                if h < 48 {
                    format!(" · {h}h left")
                } else {
                    format!(" · {}d left", h / 24)
                }
            })
            .unwrap_or_default();
        format!(
            "{}. {} {}\n\u{00a0}\u{00a0}\u{00a0}{who} {:.0}¢ → {now} · {pnl}{left}",
            first + i,
            side_dot(b.side),
            html::b(&truncate(&one_line(&b.question), 60)),
            b.entry_price * 100.0,
        )
    };
    views
        .iter()
        .enumerate()
        .map(entry)
        .collect::<Vec<_>>()
        .join("\n")
}

/// One page of an open-bets list: `title · count`, totals over all bets, then
/// the entries of `page` (zero-based, already clamped).
pub fn bets_page(title: &str, views: &[OpenBetView], page: usize, page_size: usize) -> String {
    let pages = views.len().div_ceil(page_size).max(1);
    let paging = if pages > 1 {
        format!(" · page {}/{pages}", page + 1)
    } else {
        String::new()
    };
    let start = (page * page_size).min(views.len());
    let end = (start + page_size).min(views.len());
    format!(
        "{title} · {}{paging}\n{}\n\n{}",
        views.len(),
        bets_totals(views),
        bet_entries(&views[start..end], start + 1)
    )
}

/// Button label matching entry `n` of [`bet_entries`].
pub fn bet_button_label(n: usize, bet: &Bet) -> String {
    format!(
        "{n}. {} {}",
        side_dot(bet.side),
        truncate(&bet.question, 34)
    )
}

/// Body of the resolution / early-exit message.
///
/// `exit_price == None` renders a resolution; `Some(p)` an early exit sold at
/// `p`. `trader` is the copied trader's raw name. `extra` is an already-HTML
/// line.
pub fn close_text(
    r: &ResolvedBet,
    trader: Option<&str>,
    exit_price: Option<f64>,
    extra: Option<&str>,
) -> String {
    let copy = r.strategy.starts_with("copy:");
    let who = match trader {
        Some(t) => format!("👥 {}", html::escape(&one_line(t))),
        None => format!(
            "{} {}",
            strategy_label(&r.strategy),
            html::escape(&r.strategy)
        ),
    };
    let title = match (exit_price.is_some(), copy, r.won) {
        (true, true, _) => "↩️ <b>Copy Exit</b>",
        (true, false, _) => "🚨 <b>Early Exit</b>",
        (false, _, true) => "✅ <b>Bet WON</b>",
        (false, _, false) => "❌ <b>Bet LOST</b>",
    };
    let mut lines = vec![
        format!("{title} ({who})"),
        String::new(),
        format!("📋 {}", html::i(&one_line(&r.question))),
    ];
    let mut side = format!(
        "🎲 Side: <b>{} {}</b> — {:.1} shares @ <code>{:.1}¢</code>",
        side_dot(r.side),
        r.side,
        r.shares,
        r.entry_price * 100.0
    );
    if let Some(p) = exit_price {
        side.push_str(&format!(" → <code>{:.1}¢</code>", p * 100.0));
    }
    lines.push(side);
    if let Some(e) = extra {
        lines.push(e.to_string());
    }
    if !copy && exit_price.is_none() {
        lines.push(format!(
            "{} Edge: <code>{:+.1}%</code> | Conf: <code>{:.0}%</code>",
            source_icon(&r.source),
            r.edge * 100.0,
            r.confidence * 100.0
        ));
    }
    let invested = r.cost + r.entry_fee;
    let roi = if invested > 0.0 {
        r.pnl / invested * 100.0
    } else {
        0.0
    };
    lines.push(format!(
        "💵 Stake: <code>€{:.2}</code> → PnL: <code>€{:+.2}</code> ({roi:+.0}%)",
        r.cost, r.pnl
    ));
    let owner = if copy { "Trader" } else { "Strategy" };
    lines.push(String::new());
    lines.push(format!(
        "💰 {owner} bankroll: <code>€{:.2}</code>",
        r.bankroll
    ));
    lines.push(format!(
        "📊 {owner}: {}W/{}L <code>€{:+.2}</code> | All: {}W/{}L <code>€{:+.2}</code>",
        r.strat_wins, r.strat_losses, r.strat_pnl, r.total_wins, r.total_losses, r.total_pnl
    ));
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::portfolio::BetContext;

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
                Button::Callback { text, data, .. } => Some((text.clone(), data.clone())),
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
        let t = bet_card(&b, true, false, &BetLive::default()).text;
        assert!(
            t.contains("• a\n• b\n• Fee €0.05\n• Early exit: stop loss"),
            "{t}"
        );
    }

    #[test]
    fn alert_card_toggle_keeps_alert_marker() {
        let b = bet();
        let c = bet_card(&b, false, true, &BetLive::default());
        assert!(cb_data(&c).contains(&("🧠 Why?".into(), "v1:bet:5:a:why".into())));
        let e = bet_card(&b, true, true, &BetLive::default());
        assert!(cb_data(&e).contains(&("▲ Less".into(), "v1:bet:5:a".into())));
    }

    #[test]
    fn card_escapes_question() {
        let mut b = bet();
        b.question = "A<B".into();
        assert!(
            bet_card(&b, false, false, &BetLive::default())
                .text
                .contains("A&lt;B")
        );
    }

    #[test]
    fn card_keyboard_toggle_and_url() {
        let b = bet();
        let c = bet_card(&b, false, false, &BetLive::default());
        assert!(cb_data(&c).contains(&("🧠 Why?".into(), "v1:bet:5:why".into())));
        let e = bet_card(&b, true, false, &BetLive::default());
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
            !bet_card(&nb, false, false, &BetLive::default())
                .keyboard
                .rows
                .iter()
                .flatten()
                .any(|b| matches!(b, Button::Url { .. }))
        );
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
        let c = bet_card(&b, false, false, &BetLive::default());
        assert!(
            c.keyboard
                .rows
                .iter()
                .flatten()
                .any(|x| matches!(x, Button::Url { .. }))
        );
        assert!(cb_data(&c).contains(&("🧠 Why?".into(), "v1:bet:5:why".into())));
        let e = bet_card(&b, true, false, &BetLive::default());
        assert!(cb_data(&e).contains(&("▲ Less".into(), "v1:bet:5".into())));
    }

    fn live(yes_price: Option<f64>, account: Option<Account>) -> BetLive {
        BetLive { yes_price, account }
    }

    fn with_signal(mut b: Bet) -> Bet {
        b.context = Some(BetContext {
            news_headlines: vec!["h1 & co".into(), "h2".into(), "h3".into(), "h4".into()],
            signal: Some(SignalMeta {
                volume: 101_000.0,
                likelihood_ratio: 1.84,
                news_count: 1,
                correlation: "no overlap".into(),
                price_move: false,
            }),
            ..Default::default()
        });
        b
    }

    fn copy(trader: &str) -> Bet {
        let mut b = bet();
        b.strategy = "copy:0x123456".into();
        b.source = "copy_trade".into();
        b.side = BetSide::No;
        b.copy_ref = Some(CopyRef {
            trader: trader.into(),
            wallet: "0x1".into(),
            price: 0.588,
            size_usd: 17_300.0,
            rank: Some(12),
            pnl: Some(884_000.0),
        });
        b
    }

    #[test]
    fn model_alert_card_content() {
        let account = Account::Strategy {
            bankroll: 394.0,
            open: 2,
            signals_today: 3,
            max_signals: Some(10),
        };
        let t = bet_card(&with_signal(bet()), false, true, &live(None, Some(account))).text;
        for want in [
            "🎯 New bet · ⚖️ balanced\n🟢 YES  <b>Will it rain?</b>\n\n",
            "💵 €4.10 at 41.0¢ → wins +€5.65",
            "🤖 XGBoost says 55%, market 40% · edge +15.0%",
            "🔒 Confidence 70% · Kelly 5.0%",
            "💧 Volume $101.0K · 📰 1 article\n",
            "💰 Bankroll €394.00 · 2 open · 3/10 signals today",
        ] {
            assert!(t.contains(want), "missing {want:?} in\n{t}");
        }
        assert!(!t.contains("Why this bet"));
    }

    #[test]
    fn price_move_bet_has_its_own_title() {
        let mut b = with_signal(bet());
        b.context
            .as_mut()
            .unwrap()
            .signal
            .as_mut()
            .unwrap()
            .price_move = true;
        let t = bet_card(&b, false, true, &BetLive::default()).text;
        assert!(
            t.starts_with("⚡ New bet on a price move · ⚖️ balanced"),
            "{t}"
        );
    }

    #[test]
    fn card_without_signal_details_leaves_the_line_out() {
        let t = bet_card(&bet(), true, false, &BetLive::default()).text;
        assert!(!t.contains("Volume"));
        assert!(!t.contains("Likelihood"));
    }

    #[test]
    fn copy_card_content() {
        let account = Account::Trader {
            wins: 9,
            losses: 8,
            pnl: -6.85,
            bankroll: 182.6,
        };
        let t = bet_card(&copy("al<ice>"), true, true, &live(None, Some(account))).text;
        for want in [
            "👥 New copy · al&lt;ice&gt; (#12, $884K)\n🔴 NO  ",
            "👤 They bet $17.3K at 58.8¢",
            "🤝 With us: 9W/8L · −€6.85 · bankroll €182.60",
            "• Mirrors al&lt;ice&gt;'s NO buy",
        ] {
            assert!(t.contains(want), "missing {want:?} in\n{t}");
        }
        assert!(!t.contains("edge"));
    }

    #[test]
    fn copy_name_drops_the_old_suffix() {
        let b = copy("bob | Rank #4 | PnL $2310k");
        assert_eq!(b.copy_ref.unwrap().name(), "bob");
        let b = copy("bob | PnL $2310k");
        assert_eq!(b.copy_ref.unwrap().name(), "bob");
    }

    #[test]
    fn stored_copy_without_standing_still_loads() {
        let c: CopyRef =
            serde_json::from_str(r#"{"trader":"bob","wallet":"0x1","price":0.5,"size_usd":10.0}"#)
                .unwrap();
        assert_eq!(trader_title(&c), "bob");
    }

    #[test]
    fn live_price_for_open_bets_only() {
        let mut b = bet();
        let t = bet_card(&b, false, false, &live(Some(0.50), None)).text;
        assert!(t.contains("📈 Now 50.0¢ · PnL <b>+€0.90</b>"), "{t}");
        b.side = BetSide::No;
        let t = bet_card(&b, false, false, &live(Some(0.80), None)).text;
        assert!(t.contains("📉 Now 20.0¢ · PnL <b>−€2.10</b>"), "{t}");
        b.resolved = true;
        let t = bet_card(&b, false, false, &live(Some(0.80), None)).text;
        assert!(!t.contains("Now "), "{t}");
    }

    #[test]
    fn why_block_has_reasons_and_three_headlines() {
        let mut b = with_signal(bet());
        b.reasoning = "first <x>\nline | second".into();
        let t = bet_card(&b, true, false, &BetLive::default()).text;
        for want in [
            "• first &lt;x&gt; line\n• second\n• Likelihood ratio 1.84\n• Correlation check: no overlap\n• Fee €0.05",
            "📰 h1 &amp; co",
        ] {
            assert!(t.contains(want), "missing {want:?} in\n{t}");
        }
        assert!(!t.contains("h4"));
    }

    #[test]
    fn model_reasoning_is_restated_for_our_side() {
        let mut b = bet();
        b.side = BetSide::No;
        let f = |b: &Bet, t: &str| side_reasoning(b, t);
        assert_eq!(
            f(&b, "ML: 33.0% (market 36.0%, 2 news matched)"),
            "Model gives NO 67.0%, market 64.0%, 2 news matched"
        );
        assert_eq!(
            f(&b, "ML (WS trigger): 33.0% (market 36.0%)"),
            "Model gives NO 67.0%, market 64.0%"
        );
        b.side = BetSide::Yes;
        assert_eq!(
            f(&b, "ML: 33.0% (market 36.0%)"),
            "Model gives YES 33.0%, market 36.0%"
        );
        assert_eq!(f(&b, "ML: odd"), "ML: odd");
        assert_eq!(f(&b, "Polls moved"), "Polls moved");
    }

    #[test]
    fn closed_alert_leads_with_the_stamp_and_keeps_only_the_link() {
        let mut b = bet();
        b.resolved = true;
        b.won = Some(true);
        b.pnl = Some(12.4);
        let account = Account::Trader {
            wins: 1,
            losses: 0,
            pnl: 1.0,
            bankroll: 1.0,
        };
        let c = bet_card(&b, false, true, &live(None, Some(account)));
        assert!(
            c.text.starts_with("<b>✅ WON +€12.40</b>\n\n"),
            "{}",
            c.text
        );
        assert!(!c.text.contains("→ wins"));
        assert!(!c.text.contains("bankroll"));
        assert!(cb_data(&c).is_empty());
        assert_eq!(c.keyboard.rows.len(), 1);
    }

    #[test]
    fn footer_only_on_alert_cards() {
        assert!(bet_card(&bet(), false, true, &BetLive::default()).footer);
        assert!(!bet_card(&bet(), false, false, &BetLive::default()).footer);
    }

    #[test]
    fn closing_time_wording() {
        let at = |s: &str| s.parse::<DateTime<Utc>>().unwrap();
        let mut b = bet();
        let line = |b: &Bet, now: &str| closes_line(b, at(now)).unwrap();
        assert_eq!(
            line(&b, "2026-12-29T13:30:00Z"),
            "⏰ Closes in 47h (31 Dec, 12:30 UTC)"
        );
        assert_eq!(
            line(&b, "2026-12-20T12:30:00Z"),
            "⏰ Closes in 11d (31 Dec, 12:30 UTC)"
        );
        assert_eq!(
            line(&b, "2027-01-01T00:00:00Z"),
            "⏰ Closed 31 Dec 2026, 12:30 UTC, waiting for the result"
        );
        b.resolved = true;
        assert_eq!(
            line(&b, "2026-12-20T12:30:00Z"),
            "⏰ Closing date 31 Dec, 12:30 UTC"
        );
        b.end_date = Some("soon".into());
        assert_eq!(closes_line(&b, Utc::now()), None);
    }

    #[test]
    fn bets_page_numbers_entries_and_totals_all_bets() {
        let mut b = bet();
        b.end_date = None;
        let bets = [b.clone(), b.clone(), b];
        let views: Vec<OpenBetView> = bets
            .iter()
            .zip([Some(0.5), None, Some(0.5)])
            .map(|(bet, current_yes_price)| OpenBetView {
                bet,
                current_yes_price,
            })
            .collect();
        let t = bets_page("T", &views, 1, 2);
        assert!(t.starts_with("T · 3 · page 2/2\n"), "{t}");
        assert!(
            t.contains("At risk €12.30 · Unrealized <b>+€1.80</b> (+22%) · 1 without a price"),
            "{t}"
        );
        assert!(t.contains("\n3. 🟢 <b>Will it rain?</b>\n"), "{t}");
        assert!(t.contains("⚖️ 40¢ → 50¢ · <b>+€0.90</b> (+22%)"), "{t}");
        assert!(!t.contains("\n1. "), "{t}");
        let first = bets_page("T", &views, 0, 2);
        assert!(first.contains("⚖️ 40¢ → ? · n/a"), "{first}");
    }

    #[test]
    fn result_message_for_a_model_bet() {
        let won = close_text(&resolved("A<B\nC"), None, None, Some("tail"));
        assert!(
            won.starts_with("✅ <b>Bet WON</b> (🔥 aggressive)"),
            "{won}"
        );
        assert!(won.contains("<i>A&lt;B C</i>"));
        assert!(won.contains("\ntail\n"));
        assert!(won.contains("Edge: <code>+10.0%</code>"));
        assert!(won.contains("💰 Strategy bankroll"));
        let mut l = resolved("q");
        l.won = false;
        l.pnl = -4.0;
        assert!(close_text(&l, None, None, None).contains("<b>Bet LOST</b>"));
    }

    #[test]
    fn early_exit_shows_both_prices_stake_and_return() {
        let ex = close_text(&resolved("q"), None, Some(0.55), Some("💡 Reason: stop"));
        assert!(ex.contains("🚨 <b>Early Exit</b>"));
        assert!(ex.contains(
            "@ <code>40.0¢</code> → <code>55.0¢</code>\n💡 Reason: stop\n\
             💵 Stake: <code>€4.00</code> → PnL: <code>€+6.00</code> (+150%)"
        ));
        assert!(!ex.contains("Edge"));
    }

    #[test]
    fn copy_results_name_the_trader() {
        let mut r = resolved("q");
        r.strategy = "copy:0x123456".into();
        let ex = close_text(&r, Some("M&K"), Some(0.55), None);
        assert!(ex.starts_with("↩️ <b>Copy Exit</b> (👥 M&amp;K)"), "{ex}");
        assert!(ex.contains("💰 Trader bankroll"));
        assert!(ex.contains("📊 Trader: 2W/1L"));
        let won = close_text(&r, Some("M&K"), None, None);
        assert!(!won.contains("Edge"), "{won}");
    }
}
