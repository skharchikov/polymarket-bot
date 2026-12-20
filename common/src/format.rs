//! Shared Telegram message formatting utilities.

use crate::storage::portfolio::Bet;
use crate::telegram::cards::money;
use crate::telegram::html;
use crate::telegram::notifier::TELEGRAM_MAX_CHARS;

/// Render a trader's display name as an HTML link to their Polymarket profile.
///
/// Falls back to a wallet prefix when the name is blank, so the link text is
/// never empty. Text and URL are escaped by [`html::link`].
pub fn profile_link(name: &str, wallet: &str) -> String {
    let name = name.trim();
    let short = &wallet[..8.min(wallet.len())];
    let text = if !name.is_empty() {
        name
    } else if !short.is_empty() {
        short
    } else {
        "trader"
    };
    html::link(text, &format!("https://polymarket.com/profile/{wallet}"))
}

/// A name the trader chose. Accounts without one report their wallet address
/// plus a timestamp, which is dropped along with blanks.
pub fn chosen_name(name: String) -> Option<String> {
    let auto = name.strip_prefix("0x").is_some_and(|rest| {
        rest.len() >= 40 && rest.bytes().take(40).all(|b| b.is_ascii_hexdigit())
    });
    (!auto && !name.trim().is_empty()).then_some(name)
}

/// Get emoji label for a strategy name.
pub fn strategy_label(name: &str) -> &'static str {
    match name {
        "aggressive" => "🔥",
        "balanced" => "⚖️",
        "conservative" => "🛡️",
        _ => "📊",
    }
}

/// Get emoji icon for a signal source name.
pub fn source_icon(source: &str) -> &'static str {
    match source {
        "xgboost" => "🤖",
        "llm_consensus" => "🧠",
        "copy_trade" => "👥",
        _ => "📊",
    }
}

/// Format a dollar amount into a compact human-readable string.
///
/// * ≥ 1 000 000 → `$1.2M`
/// * ≥ 1 000     → `$890K`
/// * otherwise   → `$123`
pub fn format_dollars(value: f64) -> String {
    let abs = value.abs();
    let sign = if value < 0.0 { "-" } else { "" };
    if abs >= 1_000_000.0 {
        format!("{sign}${:.1}M", abs / 1_000_000.0)
    } else if abs >= 1_000.0 {
        format!("{sign}${:.0}K", abs / 1_000.0)
    } else {
        format!("{sign}${:.0}", abs)
    }
}

/// Compute win-rate as a percentage.  Returns `0.0` when there are no resolved bets.
pub fn win_rate(wins: usize, losses: usize) -> f64 {
    if wins + losses == 0 {
        return 0.0;
    }
    wins as f64 / (wins + losses) as f64 * 100.0
}

/// Enriched view of an open bet with live market data.
pub struct OpenBetView<'a> {
    pub bet: &'a Bet,
    pub current_yes_price: Option<f64>,
}

impl<'a> OpenBetView<'a> {
    /// Current price on the bet's side.
    pub fn current_price(&self) -> Option<f64> {
        self.current_yes_price
            .map(|p| self.bet.side.price_from_yes(p))
    }

    /// Unrealized PnL in EUR.
    pub fn unrealized(&self) -> Option<f64> {
        self.current_price()
            .map(|cur| self.bet.shares * cur - self.bet.cost)
    }
}

pub fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let truncated: String = s.chars().take(max).collect();
        format!("{truncated}...")
    }
}

/// Per-strategy performance row for `/stats`.
pub struct StratStats {
    pub name: String,
    pub bankroll: f64,
    pub roi: f64,
    pub pnl: f64,
    pub wins: usize,
    pub losses: usize,
    pub open: usize,
}

/// Per-source performance row for `/stats`.
pub struct SourceStats {
    pub name: String,
    pub wins: usize,
    pub losses: usize,
    pub pnl: f64,
}

/// Aggregate copy-trade figures for `/stats`.
pub struct CopyTradeSummary {
    pub traders: usize,
    pub open: usize,
    pub wins: usize,
    pub losses: usize,
    pub pnl: f64,
    pub bankroll: f64,
    pub unrealized: f64,
    pub exposure: f64,
}

/// All data required to render the `/stats` message.
pub struct StatsData {
    pub ml_bankroll: f64,
    pub starting: f64,
    pub total_pnl: f64,
    pub total_wins: usize,
    pub total_losses: usize,
    pub total_open: usize,
    pub ml_unrealized: f64,
    pub ml_exposure: f64,
    pub strategies: Vec<StratStats>,
    pub sources: Vec<SourceStats>,
    pub copy_trade: Option<CopyTradeSummary>,
}

/// Render the `/stats` message from structured data.
pub fn format_stats(data: &StatsData) -> String {
    let total_roi = if data.starting > 0.0 {
        data.total_pnl / data.starting * 100.0
    } else {
        0.0
    };
    let total_wr = win_rate(data.total_wins, data.total_losses);

    let ml_unrealized_section = if data.total_open > 0 {
        format!(
            "\n📈 Unrealized: <code>€{:+.2}</code> (€{:.2} deployed)\n",
            data.ml_unrealized, data.ml_exposure
        )
    } else {
        String::new()
    };

    let strat_lines: Vec<String> = data
        .strategies
        .iter()
        .map(|s| {
            let label = strategy_label(&s.name);
            let s_wr = win_rate(s.wins, s.losses);
            format!(
                "{label} <b>{name}</b>\n\
                 \u{00a0}\u{00a0}💰 <code>€{bankroll:.2}</code> | ROI <code>{roi:+.1}%</code>\n\
                 \u{00a0}\u{00a0}💵 PnL <code>€{pnl:+.2}</code> | {wins}W/{losses}L ({wr:.0}%)\n\
                 \u{00a0}\u{00a0}🔓 {open} open",
                name = html::escape(&s.name),
                bankroll = s.bankroll,
                roi = s.roi,
                pnl = s.pnl,
                wins = s.wins,
                losses = s.losses,
                wr = s_wr,
                open = s.open,
            )
        })
        .collect();

    let mut source_lines = Vec::new();
    for src in &data.sources {
        let label = source_icon(&src.name);
        let src_wr = win_rate(src.wins, src.losses);
        source_lines.push(format!(
            "{label} <b>{name}</b>: {wins}W/{losses}L ({wr:.0}%) | PnL <code>€{pnl:+.2}</code>",
            name = html::escape(&src.name),
            wins = src.wins,
            losses = src.losses,
            wr = src_wr,
            pnl = src.pnl,
        ));
    }
    let source_section = if source_lines.is_empty() {
        String::new()
    } else {
        format!("\n\n📡 <b>By Source</b>\n{}", source_lines.join("\n"))
    };

    let copy_bankroll = data
        .copy_trade
        .as_ref()
        .map(|ct| ct.bankroll)
        .unwrap_or(0.0);
    let total_bankroll = data.ml_bankroll + copy_bankroll;

    let bankroll_line = if copy_bankroll > 0.0 {
        format!(
            "💰 Bankroll: <code>€{total:.2}</code> (ML <code>€{ml:.2}</code> + Copy <code>€{copy:.2}</code>) | started: <code>€{starting:.2}</code>",
            total = total_bankroll,
            ml = data.ml_bankroll,
            copy = copy_bankroll,
            starting = data.starting,
        )
    } else {
        format!(
            "💰 Bankroll: <code>€{:.2}</code> (started: <code>€{:.2}</code>)",
            data.ml_bankroll, data.starting,
        )
    };

    let copy_section = match &data.copy_trade {
        Some(ct) if ct.traders > 0 => {
            let copy_wr = win_rate(ct.wins, ct.losses);
            let copy_unrealized = if ct.open > 0 {
                format!(
                    "\n  📈 Unrealized: <code>€{:+.2}</code> (€{:.2} deployed)",
                    ct.unrealized, ct.exposure
                )
            } else {
                String::new()
            };
            format!(
                "\n\n👥 <b>Copy Trading</b> ({} traders)\n\
                 \u{00a0}\u{00a0}💰 <code>€{bankroll:.2}</code> | PnL <code>€{pnl:+.2}</code>\n\
                 \u{00a0}\u{00a0}📋 {wins}W/{losses}L ({wr:.0}%) | {open} open{copy_unrealized}",
                ct.traders,
                bankroll = ct.bankroll,
                pnl = ct.pnl,
                wins = ct.wins,
                losses = ct.losses,
                wr = copy_wr,
                open = ct.open,
            )
        }
        _ => String::new(),
    };

    format!(
        "📊 <b>Bot Statistics</b>\n\n\
         {bankroll_line}\n\
         💵 ML PnL: <code>€{pnl:+.2}</code> | ROI: <code>{roi:+.1}%</code>\n\
         {ml_unrealized_section}\
         📋 {wins}W / {losses}L ({wr:.0}%) | {open} open\n\n\
         {strat_details}{source_section}{copy_section}",
        pnl = data.total_pnl,
        roi = total_roi,
        wins = data.total_wins,
        losses = data.total_losses,
        wr = total_wr,
        open = data.total_open,
        strat_details = strat_lines.join("\n\n"),
    )
}

/// Aggregate data for the copy-trading `/stats` command.
pub struct CopyStatsData {
    pub traders: usize,
    pub total_bankroll: f64,
    pub starting_bankroll: f64,
    pub wins: usize,
    pub losses: usize,
    pub pnl: f64,
    pub open: usize,
    pub unrealized: f64,
    pub exposure: f64,
    pub trader_rows: Vec<TraderRow>,
}

/// Render the copy-trading `/stats` message.
pub fn format_copy_stats(data: &CopyStatsData) -> String {
    if data.traders == 0 {
        return "📊 <b>Copy Trading Stats</b>\n\nNo traders followed yet.\nUse <code>/follow &lt;wallet&gt;</code> to start.".to_string();
    }

    let wr = win_rate(data.wins, data.losses);
    let roi_str = if data.starting_bankroll > 0.0 {
        format!(
            "<code>{:+.1}%</code>",
            data.pnl / data.starting_bankroll * 100.0
        )
    } else {
        "—".to_string()
    };

    let unrealized_line = if data.open > 0 {
        format!(
            "\n📈 Unrealized: <code>€{:+.2}</code> (€{:.2} deployed)",
            data.unrealized, data.exposure
        )
    } else {
        String::new()
    };

    let mut msg = format!(
        "📊 <b>Copy Trading Stats</b>\n\n\
         👥 Traders followed: {traders}\n\
         💰 Bankroll: <code>€{bankroll:.2}</code> (started: <code>€{starting:.2}</code>)\n\
         💵 PnL: <code>€{pnl:+.2}</code> (ROI {roi})\n\
         📋 Record: {wins}W/{losses}L ({wr:.0}%) | {open} open{unrealized}",
        traders = data.traders,
        bankroll = data.total_bankroll,
        starting = data.starting_bankroll,
        pnl = data.pnl,
        roi = roi_str,
        wins = data.wins,
        losses = data.losses,
        wr = wr,
        open = data.open,
        unrealized = unrealized_line,
    );

    if !data.trader_rows.is_empty() {
        msg.push_str("\n\n━━━━━━━━━━━━━━━━━━");
        let mut entries = Vec::with_capacity(data.trader_rows.len());
        for t in &data.trader_rows {
            let roi_str = if t.starting_bankroll > 0.0 {
                format!("<code>{:+.1}%</code>", t.pnl / t.starting_bankroll * 100.0)
            } else {
                "—".to_string()
            };
            let open_str = if t.open > 0 {
                format!("   {} open", t.open)
            } else {
                String::new()
            };
            let name_link = profile_link(&t.name, &t.wallet);
            entries.push(format!(
                "👤 {name}   <code>€{bankroll:.2}</code>   {wins}W/{losses}L   <code>€{pnl:+.2}</code> ({roi}){open}",
                name = name_link,
                bankroll = t.bankroll,
                wins = t.wins,
                losses = t.losses,
                pnl = t.pnl,
                roi = roi_str,
                open = open_str,
            ));
        }
        return fit_list(msg, &entries, "\n", TELEGRAM_MAX_CHARS);
    }

    msg
}

/// A single followed-trader row for `/traders`.
pub struct TraderRow {
    pub name: String,
    pub wallet: String,
    pub wallet_short: String,
    pub rank: Option<i32>,
    pub poly_pnl: Option<f64>,
    pub poly_pnl_month: Option<f64>,
    pub bankroll: f64,
    pub starting_bankroll: f64,
    pub wins: usize,
    pub losses: usize,
    pub pnl: f64,
    pub open: usize,
}

/// A single subscriber row for the owner-only `/subscribers` view.
pub struct SubscriberRow {
    pub chat_id: String,
    pub username: Option<String>,
    pub first_name: Option<String>,
    pub active: bool,
    pub last_seen: chrono::DateTime<chrono::Utc>,
}

/// `header` and as many `entries` as fit in `max` visible characters, then
/// how many are left out.
fn fit_list(header: String, entries: &[String], sep: &str, max: usize) -> String {
    const MORE_ROOM: usize = 24;
    let mut out = header;
    let mut len = html::visible_len(&out);
    for (i, e) in entries.iter().enumerate() {
        let add = html::visible_len(sep) + html::visible_len(e);
        if len + add + MORE_ROOM > max {
            out.push_str(&format!("{sep}…and {} more", entries.len() - i));
            return out;
        }
        out.push_str(sep);
        out.push_str(e);
        len += add;
    }
    out
}

/// Render the owner-only `/subscribers` list (active first) in at most `max`
/// visible characters.
pub fn format_subscribers(rows: &[SubscriberRow], max: usize) -> String {
    if rows.is_empty() {
        return "👥 <b>Subscribers</b>\n\nNo subscribers yet.".to_string();
    }
    let active = rows.iter().filter(|r| r.active).count();
    let header = format!(
        "👥 <b>Subscribers</b> ({active} active / {} total)\n",
        rows.len()
    );
    let mut lines = Vec::with_capacity(rows.len());
    for r in rows {
        let name = html::escape(
            r.username
                .as_deref()
                .or(r.first_name.as_deref())
                .unwrap_or("—"),
        );
        let status = if r.active { "" } else { " · inactive" };
        lines.push(format!(
            "• {name} — <code>{}</code> · seen {}{status}",
            html::escape(&r.chat_id),
            r.last_seen.format("%Y-%m-%d")
        ));
    }
    fit_list(header, &lines, "\n", max)
}

/// Three-line summary of one trader: Polymarket standing, then our results.
fn trader_entry(t: &TraderRow) -> String {
    let rank = t.rank.map(|r| format!(" · #{r}")).unwrap_or_default();
    let usd = |v: Option<f64>| v.map_or_else(|| "—".to_string(), format_dollars);
    format!(
        "👤 {name}{rank}\n\
         \u{00a0}\u{00a0}Polymarket {all} all time · {month} this month\n\
         \u{00a0}\u{00a0}With us {wins}W/{losses}L · <b>{pnl}</b> · €{bankroll:.2} · {open} open",
        name = profile_link(&t.name, &t.wallet),
        all = usd(t.poly_pnl),
        month = usd(t.poly_pnl_month),
        wins = t.wins,
        losses = t.losses,
        pnl = money(t.pnl),
        bankroll = t.bankroll,
        open = t.open,
    )
}

/// Render the followed-traders list.
pub fn format_traders(traders: &[TraderRow]) -> String {
    if traders.is_empty() {
        return "👥 <b>Followed traders</b>\n\nNo traders followed yet.".to_string();
    }
    let entries: Vec<String> = traders.iter().map(trader_entry).collect();
    let header = format!("👥 <b>Followed traders</b> ({})", traders.len());
    fit_list(header, &entries, "\n\n", TELEGRAM_MAX_CHARS)
}

/// Render the list of traders we copied before.
pub fn format_past_traders(traders: &[TraderRow]) -> String {
    if traders.is_empty() {
        return "🕓 <b>Previously followed</b>\n\nNobody here.".to_string();
    }
    let entries: Vec<String> = traders.iter().map(trader_entry).collect();
    let header = format!("🕓 <b>Previously followed</b> ({})", traders.len());
    fit_list(header, &entries, "\n\n", TELEGRAM_MAX_CHARS)
}

/// One resolved model prediction, for Brier scoring.
pub struct BrierRow {
    pub source: String,
    pub posterior: f64,
    pub market_price: f64,
    pub outcome: bool,
}

/// Mean squared error of the model posterior and of the market price.
fn brier_pair<'a>(rows: impl Iterator<Item = &'a BrierRow>) -> (f64, f64, usize) {
    let (mut model, mut market, mut n) = (0.0_f64, 0.0_f64, 0usize);
    for r in rows {
        let actual = if r.outcome { 1.0 } else { 0.0 };
        model += (r.posterior - actual).powi(2);
        market += (r.market_price - actual).powi(2);
        n += 1;
    }
    (model / n as f64, market / n as f64, n)
}

fn skill_pct(model: f64, market: f64) -> f64 {
    if market > 0.0 {
        (1.0 - model / market) * 100.0
    } else {
        0.0
    }
}

/// `/brier` reply: model vs market Brier score, overall and per source.
pub fn format_brier(rows: &[BrierRow]) -> String {
    if rows.is_empty() {
        return "🎯 <b>Model Accuracy</b>\n\nNo resolved predictions yet.".to_string();
    }
    let (model_brier, market_brier, n) = brier_pair(rows.iter());
    let skill = skill_pct(model_brier, market_brier);
    let skill_emoji = if skill > 0.0 { "✅" } else { "❌" };

    let mut source_lines = String::new();
    for source in &["xgboost", "llm_consensus"] {
        let (sb, smb, sn) = brier_pair(rows.iter().filter(|r| r.source == *source));
        if sn == 0 {
            continue;
        }
        let ss = skill_pct(sb, smb);
        let icon = if *source == "xgboost" { "🤖" } else { "🧠" };
        let se = if ss > 0.0 { "✅" } else { "❌" };
        source_lines.push_str(&format!(
            "\n{icon} <i>{source}</i>: <code>{sb:.4}</code> ({sn}) {se} <code>{ss:+.1}%</code>"
        ));
    }

    format!(
        "🎯 <b>Model Accuracy</b>\n\n\
         📊 Predictions: {n}\n\
         🤖 Model Brier: <code>{model_brier:.4}</code> (lower = better)\n\
         📈 Market Brier: <code>{market_brier:.4}</code>\n\
         {skill_emoji} Skill vs market: <code>{skill:+.1}%</code>\n\
         {source_lines}\n\n\
         <i>Brier score: 0 = perfect, 0.25 = random</i>",
    )
}

/// Inputs of the daily portfolio report.
pub struct DailyReport {
    pub bankroll: f64,
    pub starting: f64,
    pub total: i64,
    pub resolved_count: i64,
    pub wins: i64,
    pub losses: i64,
    pub total_pnl: f64,
    pub total_fees: f64,
    pub open_count: i64,
    pub open_exposure: f64,
    /// <code>(model brier, predictions, market brier)</code> when any are resolved.
    pub brier: Option<(f64, usize, f64)>,
}

pub fn format_daily_report(d: &DailyReport) -> String {
    let roi = if d.starting > 0.0 {
        (d.bankroll - d.starting) / d.starting * 100.0
    } else {
        0.0
    };
    let win_rate = if d.wins + d.losses > 0 {
        d.wins as f64 / (d.wins + d.losses) as f64 * 100.0
    } else {
        0.0
    };

    let mut msg = format!(
        "\u{1f4ca} <b>Daily Portfolio Report</b>\n\n\
         \u{1f4b0} Bankroll: <code>\u{20ac}{bankroll:.2}</code>\n\
         \u{1f4c8} Starting: <code>\u{20ac}{starting:.2}</code>\n\
         \u{1f4b5} Total PnL: <code>\u{20ac}{total_pnl:+.2}</code>\n\
         \u{1f4c9} Total fees: <code>\u{20ac}{total_fees:.2}</code>\n\
         \u{1f3af} ROI: <code>{roi:+.1}%</code>\n\n\
         \u{1f4cb} <b>Stats:</b>\n\
         Total bets: {total}\n\
         Resolved: {resolved_count} (\u{2705} {wins}W / \u{274c} {losses}L)\n\
         Win rate: {win_rate:.0}%\n\
         Open: {open_count} (\u{20ac}{open_exposure:.2} exposed)\n",
        bankroll = d.bankroll,
        starting = d.starting,
        total_pnl = d.total_pnl,
        total_fees = d.total_fees,
        total = d.total,
        resolved_count = d.resolved_count,
        wins = d.wins,
        losses = d.losses,
        open_count = d.open_count,
        open_exposure = d.open_exposure,
    );

    if let Some((brier, n_preds, market_brier)) = d.brier {
        let skill = skill_pct(brier, market_brier);
        msg.push_str(&format!(
            "\n\u{1f3af} <b>Model accuracy ({n_preds} predictions):</b>\n\
             Brier score: <code>{brier:.4}</code> (market: <code>{market_brier:.4}</code>)\n\
             Skill vs market: <code>{skill:+.1}%</code>\n",
        ));
    }
    msg
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::portfolio::BetSide;
    use chrono::Utc;

    #[test]
    fn long_trader_lists_fit_and_say_what_is_left_out() {
        let row = |_| make_trader_row("a fairly long trader name", 520.0, 400.0, 9, 3, 85.2, 2);
        let twenty: Vec<TraderRow> = (0..20).map(row).collect();
        assert_eq!(format_traders(&twenty).matches("With us").count(), 20);
        let many: Vec<TraderRow> = (0..200).map(row).collect();
        let out = format_traders(&many);
        assert!(html::visible_len(&out) <= TELEGRAM_MAX_CHARS);
        let shown = out.matches("With us").count();
        assert!(
            out.ends_with(&format!("…and {} more", 200 - shown)),
            "{out}"
        );
    }

    #[test]
    fn test_format_subscribers_empty_and_counts() {
        assert!(format_subscribers(&[], 4096).contains("No subscribers"));
        let rows = vec![
            SubscriberRow {
                chat_id: "111".into(),
                username: Some("alice".into()),
                first_name: Some("Alice".into()),
                active: true,
                last_seen: Utc::now(),
            },
            SubscriberRow {
                chat_id: "222".into(),
                username: None,
                first_name: Some("Bob".into()),
                active: false,
                last_seen: Utc::now(),
            },
        ];
        let out = format_subscribers(&rows, 4096);
        assert!(out.contains("1 active / 2 total"));
        assert!(out.contains("alice") && out.contains("<code>111</code>"));
        assert!(out.contains("Bob") && out.contains("inactive"));
    }

    #[test]
    fn test_trader_row_has_starting_bankroll() {
        let row = TraderRow {
            name: "alice".to_string(),
            wallet: "0xabc".to_string(),
            wallet_short: "0xabc123".to_string(),
            rank: None,
            poly_pnl: None,
            poly_pnl_month: None,
            bankroll: 500.0,
            starting_bankroll: 400.0,
            wins: 3,
            losses: 1,
            pnl: 100.0,
            open: 2,
        };
        assert!((row.starting_bankroll - 400.0).abs() < 0.001);
    }

    #[test]
    fn auto_generated_names_are_dropped() {
        let auto = "0xEaab5847277E54bAC3b3c63d4306F08208Fdb786-1795660926723";
        assert_eq!(chosen_name(auto.into()), None);
        assert_eq!(chosen_name(" ".into()), None);
        assert_eq!(chosen_name("0xAlice".into()), Some("0xAlice".into()));
    }

    #[test]
    fn test_win_rate_zero() {
        assert_eq!(win_rate(0, 0), 0.0);
    }

    #[test]
    fn test_win_rate_all_wins() {
        assert_eq!(win_rate(5, 0), 100.0);
    }

    #[test]
    fn test_win_rate_half() {
        assert!((win_rate(3, 3) - 50.0).abs() < 0.001);
    }

    #[test]
    fn test_format_dollars_thousands() {
        assert_eq!(format_dollars(1500.0), "$2K");
    }

    #[test]
    fn test_format_dollars_small() {
        let s = format_dollars(500.0);
        assert!(s.starts_with('$'));
    }

    #[test]
    fn test_format_dollars_millions() {
        assert_eq!(format_dollars(2_500_000.0), "$2.5M");
    }

    #[test]
    fn test_format_dollars_negative() {
        assert_eq!(format_dollars(-500.0), "-$500");
    }

    fn make_bet(question: &str, side: BetSide, cost: f64, shares: f64, entry: f64) -> Bet {
        Bet {
            id: 1,
            market_id: "abc123".to_string(),
            question: question.to_string(),
            side,
            entry_price: entry,
            slipped_price: entry,
            shares,
            cost,
            fee_paid: 0.0,
            estimated_prob: 0.6,
            confidence: 0.5,
            edge: 0.1,
            kelly_size: 0.05,
            reasoning: String::new(),
            end_date: None,
            context: None,
            strategy: "aggressive".to_string(),
            source: "xgboost".to_string(),
            url: String::new(),
            event_slug: None,
            placed_at: Utc::now(),
            resolved: false,
            won: None,
            pnl: None,
            resolved_at: None,
            copy_ref: None,
        }
    }

    #[test]
    fn test_truncate_short() {
        assert_eq!(truncate("hello", 10), "hello");
    }

    #[test]
    fn test_truncate_exact() {
        assert_eq!(truncate("hello", 5), "hello");
    }

    #[test]
    fn test_truncate_long() {
        assert_eq!(truncate("hello world", 5), "hello...");
    }

    #[test]
    fn test_truncate_unicode() {
        assert_eq!(truncate("héllo wörld", 5), "héllo...");
    }

    #[test]
    fn test_unrealized_yes_profit() {
        let bet = make_bet("Test?", BetSide::Yes, 10.0, 20.0, 0.5);
        let view = OpenBetView {
            bet: &bet,
            current_yes_price: Some(0.6),
        };
        // 20 shares * 0.6 - 10.0 = 2.0
        assert!((view.unrealized().unwrap() - 2.0).abs() < 0.001);
    }

    #[test]
    fn test_unrealized_no_bet() {
        let bet = make_bet("Test?", BetSide::No, 10.0, 20.0, 0.5);
        let view = OpenBetView {
            bet: &bet,
            current_yes_price: Some(0.4),
        };
        // NO side price = 1 - 0.4 = 0.6, value = 20 * 0.6 - 10 = 2.0
        assert!((view.unrealized().unwrap() - 2.0).abs() < 0.001);
    }

    #[test]
    fn test_unrealized_none_when_no_price() {
        let bet = make_bet("Test?", BetSide::Yes, 10.0, 20.0, 0.5);
        let view = OpenBetView {
            bet: &bet,
            current_yes_price: None,
        };
        assert!(view.unrealized().is_none());
    }

    fn make_stats(starting: f64, ml_bankroll: f64, total_pnl: f64) -> StatsData {
        StatsData {
            ml_bankroll,
            starting,
            total_pnl,
            total_wins: 0,
            total_losses: 0,
            total_open: 0,
            ml_unrealized: 0.0,
            ml_exposure: 0.0,
            strategies: vec![],
            sources: vec![],
            copy_trade: None,
        }
    }

    #[test]
    fn test_stats_roi_uses_pnl_not_bankroll_diff() {
        let data = make_stats(1000.0, 800.0, 50.0);
        let output = format_stats(&data);
        assert!(
            output.contains("+5.0%"),
            "expected +5.0% ROI, got: {output}"
        );
    }

    #[test]
    fn test_stats_roi_negative_loss() {
        let data = make_stats(1000.0, 950.0, -100.0);
        let output = format_stats(&data);
        assert!(
            output.contains("-10.0%"),
            "expected -10.0% ROI, got: {output}"
        );
    }

    #[test]
    fn test_stats_roi_zero_when_no_starting() {
        let data = make_stats(0.0, 0.0, 100.0);
        let output = format_stats(&data);
        assert!(
            output.contains("+0.0%"),
            "expected +0.0% ROI, got: {output}"
        );
    }

    #[test]
    fn test_stats_roi_zero_pnl() {
        let data = make_stats(1000.0, 1000.0, 0.0);
        let output = format_stats(&data);
        assert!(
            output.contains("+0.0%"),
            "expected +0.0% ROI, got: {output}"
        );
    }

    #[test]
    fn test_stats_per_strategy_roi_shown() {
        let mut data = make_stats(1000.0, 900.0, 50.0);
        data.strategies = vec![StratStats {
            name: "aggressive".to_string(),
            bankroll: 450.0,
            roi: 10.0,
            pnl: 50.0,
            wins: 3,
            losses: 1,
            open: 2,
        }];
        let output = format_stats(&data);
        assert!(
            output.contains("+10.0%"),
            "expected per-strategy ROI in output: {output}"
        );
        assert!(output.contains("aggressive"));
    }

    fn make_trader_row(
        name: &str,
        bankroll: f64,
        starting: f64,
        wins: usize,
        losses: usize,
        pnl: f64,
        open: usize,
    ) -> TraderRow {
        TraderRow {
            name: name.to_string(),
            wallet: format!("0x{name}wallet"),
            wallet_short: format!("0x{name}"),
            rank: None,
            poly_pnl: None,
            poly_pnl_month: None,
            bankroll,
            starting_bankroll: starting,
            wins,
            losses,
            pnl,
            open,
        }
    }

    fn make_copy_stats_data(trader_rows: Vec<TraderRow>) -> CopyStatsData {
        CopyStatsData {
            traders: trader_rows.len(),
            total_bankroll: 1000.0,
            starting_bankroll: 800.0,
            wins: 5,
            losses: 2,
            pnl: 200.0,
            open: 1,
            unrealized: 10.0,
            exposure: 50.0,
            trader_rows,
        }
    }

    #[test]
    fn test_format_copy_stats_no_trader_rows_no_separator() {
        // traders > 0 but trader_rows empty — aggregate renders, no separator
        let data = CopyStatsData {
            traders: 2,
            total_bankroll: 1000.0,
            starting_bankroll: 800.0,
            wins: 5,
            losses: 2,
            pnl: 200.0,
            open: 0,
            unrealized: 0.0,
            exposure: 0.0,
            trader_rows: vec![],
        };
        let output = format_copy_stats(&data);
        assert!(
            !output.contains("━"),
            "separator should not appear with no trader rows"
        );
        assert!(
            output.contains("Traders followed: 2"),
            "aggregate header must appear"
        );
    }

    #[test]
    fn test_format_copy_stats_trader_rows_appear() {
        let rows = vec![
            make_trader_row("alice", 520.0, 400.0, 9, 3, 85.2, 2),
            make_trader_row("bob", 430.0, 350.0, 6, 2, 95.1, 1),
        ];
        let data = make_copy_stats_data(rows);
        let output = format_copy_stats(&data);
        assert!(output.contains("━"), "separator must appear");
        assert!(output.contains("alice"), "alice row must appear");
        assert!(output.contains("bob"), "bob row must appear");
        assert!(output.contains("9W/3L"), "alice record must appear");
        assert!(output.contains("6W/2L"), "bob record must appear");
    }

    #[test]
    fn test_format_copy_stats_trader_roi_zero_starting() {
        let rows = vec![make_trader_row("ghost", 300.0, 0.0, 2, 1, 50.0, 0)];
        let data = make_copy_stats_data(rows);
        let output = format_copy_stats(&data);
        // ROI should show "—" when starting_bankroll is 0
        assert!(
            output.contains("—"),
            "ROI must be '—' when starting_bankroll is 0"
        );
    }

    #[test]
    fn test_profile_link_basic() {
        let link = profile_link("alice", "0xabc123");
        assert_eq!(
            link,
            "<a href=\"https://polymarket.com/profile/0xabc123\">alice</a>"
        );
    }

    #[test]
    fn test_profile_link_escapes_name() {
        let link = profile_link("a_b<c>", "0x1234567890");
        assert!(link.contains(">a_b&lt;c&gt;</a>"), "{link}");
        assert!(
            link.contains("href=\"https://polymarket.com/profile/0x1234567890\""),
            "{link}"
        );
    }

    #[test]
    fn test_profile_link_empty_name_falls_back_to_wallet() {
        let link = profile_link("", "0xabcdef12345");
        assert!(link.contains(">0xabcdef</a>"), "{link}");
    }

    #[test]
    fn test_format_traders_escapes_name_and_has_no_markdown() {
        let rows = vec![make_trader_row("x<y", 520.0, 400.0, 9, 3, 85.2, 2)];
        let output = format_traders(&rows);
        assert!(output.contains("x&lt;y"), "{output}");
        assert!(!output.contains('*'), "{output}");
    }

    #[test]
    fn traders_list_shows_polymarket_standing_and_our_record() {
        let mut r = make_trader_row("alice", 520.0, 400.0, 9, 3, 85.2, 2);
        r.rank = Some(12);
        r.poly_pnl = Some(884_000.0);
        let out = format_traders(&[r]);
        assert!(out.contains("</a> · #12"), "{out}");
        assert!(
            out.contains("Polymarket $884K all time · — this month"),
            "{out}"
        );
        assert!(
            out.contains("With us 9W/3L · <b>+€85.20</b> · €520.00 · 2 open"),
            "{out}"
        );
    }

    #[test]
    fn test_format_traders_name_is_profile_link() {
        let rows = vec![make_trader_row("alice", 520.0, 400.0, 9, 3, 85.2, 2)];
        let output = format_traders(&rows);
        assert!(
            output.contains("<a href=\"https://polymarket.com/profile/0xalicewallet\">alice</a>"),
            "trader name must be a profile link:\n{output}"
        );
        assert!(
            !output.contains("<b>alice</b>"),
            "name must not be rendered as bold plain text"
        );
    }

    #[test]
    fn test_format_copy_stats_name_is_profile_link() {
        let rows = vec![make_trader_row("bob", 430.0, 350.0, 6, 2, 95.1, 1)];
        let data = make_copy_stats_data(rows);
        let output = format_copy_stats(&data);
        assert!(
            output.contains("<a href=\"https://polymarket.com/profile/0xbobwallet\">bob</a>"),
            "trader name must be a profile link:\n{output}"
        );
    }

    // --- brier / daily report ---

    fn brier_row(source: &str, posterior: f64, market_price: f64, outcome: bool) -> BrierRow {
        BrierRow {
            source: source.to_string(),
            posterior,
            market_price,
            outcome,
        }
    }

    #[test]
    fn brier_empty() {
        assert_eq!(
            format_brier(&[]),
            "🎯 <b>Model Accuracy</b>\n\nNo resolved predictions yet."
        );
    }

    #[test]
    fn brier_overall_and_per_source() {
        let rows = vec![
            brier_row("xgboost", 0.8, 0.6, true),
            brier_row("xgboost", 0.3, 0.5, false),
            brier_row("llm_consensus", 0.4, 0.5, true),
        ];
        // model: (0.04 + 0.09 + 0.36) / 3 = 0.1633; market: (0.16+0.25+0.25)/3 = 0.22
        let out = format_brier(&rows);
        assert_eq!(
            out,
            "🎯 <b>Model Accuracy</b>\n\n\
             📊 Predictions: 3\n\
             🤖 Model Brier: <code>0.1633</code> (lower = better)\n\
             📈 Market Brier: <code>0.2200</code>\n\
             ✅ Skill vs market: <code>+25.8%</code>\n\
             \n🤖 <i>xgboost</i>: <code>0.0650</code> (2) ✅ <code>+68.3%</code>\
             \n🧠 <i>llm_consensus</i>: <code>0.3600</code> (1) ❌ <code>-44.0%</code>\n\n\
             <i>Brier score: 0 = perfect, 0.25 = random</i>"
        );
    }

    #[test]
    fn daily_report_without_brier() {
        let d = DailyReport {
            bankroll: 1100.0,
            starting: 1000.0,
            total: 10,
            resolved_count: 8,
            wins: 5,
            losses: 3,
            total_pnl: 100.0,
            total_fees: 4.5,
            open_count: 2,
            open_exposure: 30.0,
            brier: None,
        };
        assert_eq!(
            format_daily_report(&d),
            "📊 <b>Daily Portfolio Report</b>\n\n\
             💰 Bankroll: <code>€1100.00</code>\n\
             📈 Starting: <code>€1000.00</code>\n\
             💵 Total PnL: <code>€+100.00</code>\n\
             📉 Total fees: <code>€4.50</code>\n\
             🎯 ROI: <code>+10.0%</code>\n\n\
             📋 <b>Stats:</b>\n\
             Total bets: 10\n\
             Resolved: 8 (✅ 5W / ❌ 3L)\n\
             Win rate: 62%\n\
             Open: 2 (€30.00 exposed)\n"
        );
    }

    #[test]
    fn daily_report_appends_brier() {
        let d = DailyReport {
            bankroll: 0.0,
            starting: 0.0,
            total: 0,
            resolved_count: 0,
            wins: 0,
            losses: 0,
            total_pnl: 0.0,
            total_fees: 0.0,
            open_count: 0,
            open_exposure: 0.0,
            brier: Some((0.2, 12, 0.25)),
        };
        let out = format_daily_report(&d);
        assert!(out.contains("ROI: <code>+0.0%</code>"));
        assert!(out.contains("Win rate: 0%"));
        assert!(out.ends_with(
            "\n🎯 <b>Model accuracy (12 predictions):</b>\n\
             Brier score: <code>0.2000</code> (market: <code>0.2500</code>)\n\
             Skill vs market: <code>+20.0%</code>\n"
        ));
    }
}
