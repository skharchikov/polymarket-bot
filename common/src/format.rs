//! Shared Telegram message formatting utilities.

use crate::storage::portfolio::{Bet, BetSide};

/// Escape Telegram legacy-Markdown special characters in user-supplied strings.
///
/// Prevents names from external APIs from breaking `parse_mode=Markdown` messages.
pub fn escape_markdown(s: &str) -> String {
    // Escape `\` first so subsequent replacements don't double-escape.
    s.replace('\\', "\\\\")
        .replace('_', "\\_")
        .replace('*', "\\*")
        .replace('[', "\\[")
        .replace(']', "\\]")
        .replace('`', "\\`")
}

/// Render a trader's display name as a Markdown link to their Polymarket profile.
///
/// Strips Markdown-significant chars from the link text (legacy Markdown can't
/// escape inside entities) and falls back to a wallet prefix when the name is
/// empty, so the link text is never empty.
pub fn profile_link(name: &str, wallet: &str) -> String {
    let cleaned: String = name
        .chars()
        .filter(|c| !matches!(c, '[' | ']' | '(' | ')' | '_' | '*' | '`' | '\\'))
        .collect();
    let cleaned = cleaned.trim();
    let short = &wallet[..8.min(wallet.len())];
    let text = if !cleaned.is_empty() {
        cleaned
    } else if !short.is_empty() {
        short
    } else {
        "trader"
    };
    format!("[{text}](https://polymarket.com/profile/{wallet})")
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
    pub poly_url: Option<String>,
}

impl<'a> OpenBetView<'a> {
    /// Current price on the bet's side.
    fn current_price(&self) -> Option<f64> {
        self.current_yes_price
            .map(|p| self.bet.side.price_from_yes(p))
    }

    /// Unrealized PnL in EUR.
    pub fn unrealized(&self) -> Option<f64> {
        self.current_price()
            .map(|cur| self.bet.shares * cur - self.bet.cost)
    }
}

/// Format the open-bets block used in both /open
///
/// `compact = true`  → one-liner per bet
/// `compact = false` → full detail per bet (/open command)
pub fn format_open_bets(views: &[OpenBetView], compact: bool) -> String {
    if views.is_empty() {
        return "📭 No open bets".to_string();
    }

    let mut lines = Vec::with_capacity(views.len());
    let mut total_cost = 0.0_f64;
    let mut total_unrealized = 0.0_f64;

    for v in views {
        let bet = v.bet;
        total_cost += bet.cost;

        let strat_label = strategy_label(&bet.strategy);
        let side_emoji = match bet.side {
            BetSide::Yes => "🟢 YES",
            BetSide::No => "🔴 NO",
        };

        let (pnl_str, _unrealized) = match v.unrealized() {
            Some(u) => {
                total_unrealized += u;
                let pct = if bet.cost > 0.0 {
                    u / bet.cost * 100.0
                } else {
                    0.0
                };
                (format!("€{u:+.2} ({pct:+.0}%)"), u)
            }
            None => ("n/a".to_string(), 0.0),
        };

        if compact {
            let cur_str = match v.current_price() {
                Some(p) => format!("{:.0}¢", p * 100.0),
                None => "?".to_string(),
            };
            let arrow = match v.unrealized() {
                Some(u) if u > 0.01 => "📈",
                Some(u) if u < -0.01 => "📉",
                _ => "➡️",
            };
            lines.push(format!(
                "{arrow} {strat_label} {side} _{q}_ `{entry:.0}¢→{cur}` `{pnl}`",
                side = side_emoji,
                q = truncate(&bet.question, 35),
                entry = bet.entry_price * 100.0,
                cur = cur_str,
                pnl = pnl_str,
            ));
        } else {
            let source_icon = source_icon(&bet.source);
            let age_days = (chrono::Utc::now() - bet.placed_at).num_hours() as f64 / 24.0;
            let expires = format_expires(bet.end_date.as_deref());

            let cur_pnl = match v.current_price() {
                Some(cur) => format!(
                    " | PnL `{pnl}` @ `{cur:.1}¢`",
                    pnl = pnl_str,
                    cur = cur * 100.0,
                ),
                None => String::new(),
            };

            let q = truncate(&bet.question, 50);
            let q_safe: String = q
                .chars()
                .filter(|c| !matches!(c, '[' | ']' | '(' | ')'))
                .collect();
            let q_link = match &v.poly_url {
                Some(url) if !url.is_empty() => format!("[{q_safe}]({url})"),
                _ => q_safe,
            };

            lines.push(format!(
                "{strat_label} *{side}* `€{cost:.2}` → {shares:.1} shares @ `{price:.1}¢`\n\
                 \u{00a0}\u{00a0}📋 {q_link}\n\
                 \u{00a0}\u{00a0}{source_icon} Edge: `{edge:+.1}%` | Conf: `{conf:.0}%`{cur_pnl}\n\
                 \u{00a0}\u{00a0}⏰ {expires} ({age:.0}d ago)",
                side = side_emoji,
                cost = bet.cost,
                shares = bet.shares,
                price = bet.entry_price * 100.0,
                edge = bet.edge * 100.0,
                conf = bet.confidence * 100.0,
                age = age_days,
            ));
        }
    }

    let unrealized_pct = if total_cost > 0.0 {
        total_unrealized / total_cost * 100.0
    } else {
        0.0
    };

    let header = format!(
        "🔓 *Open Bets* ({count})\n\
         💰 At risk: `€{total_cost:.2}` | Unrealized: `€{total_unrealized:+.2}` ({unrealized_pct:+.1}%)",
        count = views.len(),
    );

    let separator = if compact { "\n" } else { "\n\n" };
    format!("{header}\n\n{}", lines.join(separator))
}

fn format_expires(end_date: Option<&str>) -> String {
    end_date
        .and_then(|d| {
            chrono::DateTime::parse_from_rfc3339(d)
                .map(|dt| dt.with_timezone(&chrono::Utc))
                .or_else(|_| {
                    chrono::NaiveDateTime::parse_from_str(d, "%Y-%m-%dT%H:%M:%SZ")
                        .map(|n| n.and_utc())
                })
                .ok()
        })
        .map(|dt| {
            let days_left = (dt - chrono::Utc::now()).num_days();
            format!("{days_left}d left")
        })
        .unwrap_or_default()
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
            "\n📈 Unrealized: `€{:+.2}` (€{:.2} deployed)\n",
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
                "{label} *{name}*\n\
                 \u{00a0}\u{00a0}💰 `€{bankroll:.2}` | ROI `{roi:+.1}%`\n\
                 \u{00a0}\u{00a0}💵 PnL `€{pnl:+.2}` | {wins}W/{losses}L ({wr:.0}%)\n\
                 \u{00a0}\u{00a0}🔓 {open} open",
                name = s.name,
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
            "{label} *{name}*: {wins}W/{losses}L ({wr:.0}%) | PnL `€{pnl:+.2}`",
            name = src.name,
            wins = src.wins,
            losses = src.losses,
            wr = src_wr,
            pnl = src.pnl,
        ));
    }
    let source_section = if source_lines.is_empty() {
        String::new()
    } else {
        format!("\n\n📡 *By Source*\n{}", source_lines.join("\n"))
    };

    let copy_bankroll = data
        .copy_trade
        .as_ref()
        .map(|ct| ct.bankroll)
        .unwrap_or(0.0);
    let total_bankroll = data.ml_bankroll + copy_bankroll;

    let bankroll_line = if copy_bankroll > 0.0 {
        format!(
            "💰 Bankroll: `€{total:.2}` (ML `€{ml:.2}` + Copy `€{copy:.2}`) | started: `€{starting:.2}`",
            total = total_bankroll,
            ml = data.ml_bankroll,
            copy = copy_bankroll,
            starting = data.starting,
        )
    } else {
        format!(
            "💰 Bankroll: `€{:.2}` (started: `€{:.2}`)",
            data.ml_bankroll, data.starting,
        )
    };

    let copy_section = match &data.copy_trade {
        Some(ct) if ct.traders > 0 => {
            let copy_wr = win_rate(ct.wins, ct.losses);
            let copy_unrealized = if ct.open > 0 {
                format!(
                    "\n  📈 Unrealized: `€{:+.2}` (€{:.2} deployed)",
                    ct.unrealized, ct.exposure
                )
            } else {
                String::new()
            };
            format!(
                "\n\n👥 *Copy Trading* ({} traders)\n\
                 \u{00a0}\u{00a0}💰 `€{bankroll:.2}` | PnL `€{pnl:+.2}`\n\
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
        "📊 *Bot Statistics*\n\n\
         {bankroll_line}\n\
         💵 ML PnL: `€{pnl:+.2}` | ROI: `{roi:+.1}%`\n\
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
        return "📊 *Copy Trading Stats*\n\nNo traders followed yet.\nUse `/follow <wallet>` to start.".to_string();
    }

    let wr = win_rate(data.wins, data.losses);
    let roi_str = if data.starting_bankroll > 0.0 {
        format!("`{:+.1}%`", data.pnl / data.starting_bankroll * 100.0)
    } else {
        "—".to_string()
    };

    let unrealized_line = if data.open > 0 {
        format!(
            "\n📈 Unrealized: `€{:+.2}` (€{:.2} deployed)",
            data.unrealized, data.exposure
        )
    } else {
        String::new()
    };

    let mut msg = format!(
        "📊 *Copy Trading Stats*\n\n\
         👥 Traders followed: {traders}\n\
         💰 Bankroll: `€{bankroll:.2}` (started: `€{starting:.2}`)\n\
         💵 PnL: `€{pnl:+.2}` (ROI {roi})\n\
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
        for t in &data.trader_rows {
            let roi_str = if t.starting_bankroll > 0.0 {
                format!("`{:+.1}%`", t.pnl / t.starting_bankroll * 100.0)
            } else {
                "—".to_string()
            };
            let open_str = if t.open > 0 {
                format!("   {} open", t.open)
            } else {
                String::new()
            };
            let name_link = profile_link(&t.name, &t.wallet);
            msg.push_str(&format!(
                "\n👤 {name}   `€{bankroll:.2}`   {wins}W/{losses}L   `€{pnl:+.2}` ({roi}){open}",
                name = name_link,
                bankroll = t.bankroll,
                wins = t.wins,
                losses = t.losses,
                pnl = t.pnl,
                roi = roi_str,
                open = open_str,
            ));
        }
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

/// Render the owner-only `/subscribers` list (active first).
pub fn format_subscribers(rows: &[SubscriberRow]) -> String {
    if rows.is_empty() {
        return "👥 *Subscribers*\n\nNo subscribers yet.".to_string();
    }
    let active = rows.iter().filter(|r| r.active).count();
    let mut lines = vec![format!(
        "👥 *Subscribers* ({active} active / {} total)\n",
        rows.len()
    )];
    for r in rows {
        let name = escape_markdown(
            r.username
                .as_deref()
                .or(r.first_name.as_deref())
                .unwrap_or("—"),
        );
        let status = if r.active { "" } else { " · inactive" };
        lines.push(format!(
            "• {name} — `{}` · seen {}{status}",
            r.chat_id,
            r.last_seen.format("%Y-%m-%d")
        ));
    }
    lines.join("\n")
}

/// Render the `/traders` message from a slice of rows.
pub fn format_traders(traders: &[TraderRow]) -> String {
    if traders.is_empty() {
        return "👥 *Followed Traders*\n\nNo traders followed yet.\nOwner can use `/follow <wallet>` to add one.".to_string();
    }

    let mut lines = vec![format!("👥 *Followed Traders* ({})\n", traders.len())];
    for t in traders {
        let rank = t
            .rank
            .map(|r| format!("#{r}"))
            .unwrap_or_else(|| "—".into());
        let poly_pnl = t
            .poly_pnl
            .map(|p| format!("${:.0}k", p / 1000.0))
            .unwrap_or_else(|| "—".into());
        let poly_pnl_month = t
            .poly_pnl_month
            .map(|p| format!("${:.0}k", p / 1000.0))
            .unwrap_or_else(|| "—".into());
        lines.push(format!(
            "👤 {name}\n\
             \u{00a0}\u{00a0}🔑 `{wallet}`\n\
             \u{00a0}\u{00a0}🏆 Rank: {rank} | Poly PnL: {poly_pnl} (1M: {poly_pnl_month})\n\
             \u{00a0}\u{00a0}💰 Bankroll: `€{bankroll:.2}`\n\
             \u{00a0}\u{00a0}📊 Record: {wins}W/{losses}L ({pnl:+.2}€)\n\
             \u{00a0}\u{00a0}🔓 Open: {open}",
            name = profile_link(&t.name, &t.wallet),
            wallet = t.wallet,
            bankroll = t.bankroll,
            wins = t.wins,
            losses = t.losses,
            pnl = t.pnl,
            open = t.open,
        ));
    }
    lines.join("\n")
}

/// Data for a copy-trade bet notification.
pub struct CopyBetNotif<'a> {
    pub question: &'a str,
    pub cost: f64,
    pub shares: f64,
    /// Price already multiplied by 100 (cents).
    pub price_cents: f64,
    /// Edge already multiplied by 100 (percent).
    pub edge_pct: f64,
    /// Kelly already multiplied by 100 (percent).
    pub kelly_pct: f64,
    pub ml_info: &'a str,
    pub trader_display: &'a str,
    pub wins: usize,
    pub losses: usize,
    pub trader_pnl: f64,
    pub bankroll: f64,
    pub open: usize,
}

/// Render the copy-trade bet notification message.
pub fn format_copy_bet(n: &CopyBetNotif) -> String {
    format!(
        "👥 *Copy Trade*\n\
         📋 {question}\n\
         💸 *Bet: 🟢 YES*\n\
         💵 Stake: `€{cost:.2}` ({shares:.1} shares @ `{price:.1}¢`)\n\
         📈 Edge: +{edge:.1}% | Kelly: {kelly:.1}%\n\
         {ml_info}\n\
         👤 Trader: `{trader_display}`\n\
         📊 Trader record: {wins}W/{losses}L ({pnl:+.2}€)\n\
         💰 Trader bankroll: `€{bankroll:.2}`\n\
         🔓 Open bets: {open}",
        question = n.question,
        cost = n.cost,
        shares = n.shares,
        price = n.price_cents,
        edge = n.edge_pct,
        kelly = n.kelly_pct,
        ml_info = n.ml_info,
        trader_display = n.trader_display,
        wins = n.wins,
        losses = n.losses,
        pnl = n.trader_pnl,
        bankroll = n.bankroll,
        open = n.open,
    )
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
        return "🎯 *Model Accuracy*\n\nNo resolved predictions yet.".to_string();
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
            "\n{icon} _{source}_: `{sb:.4}` ({sn}) {se} `{ss:+.1}%`"
        ));
    }

    format!(
        "🎯 *Model Accuracy*\n\n\
         📊 Predictions: {n}\n\
         🤖 Model Brier: `{model_brier:.4}` (lower = better)\n\
         📈 Market Brier: `{market_brier:.4}`\n\
         {skill_emoji} Skill vs market: `{skill:+.1}%`\n\
         {source_lines}\n\n\
         _Brier score: 0 = perfect, 0.25 = random_",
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
    /// `(model brier, predictions, market brier)` when any are resolved.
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
        "\u{1f4ca} *Daily Portfolio Report*\n\n\
         \u{1f4b0} Bankroll: `\u{20ac}{bankroll:.2}`\n\
         \u{1f4c8} Starting: `\u{20ac}{starting:.2}`\n\
         \u{1f4b5} Total PnL: `\u{20ac}{total_pnl:+.2}`\n\
         \u{1f4c9} Total fees: `\u{20ac}{total_fees:.2}`\n\
         \u{1f3af} ROI: `{roi:+.1}%`\n\n\
         \u{1f4cb} *Stats:*\n\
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
            "\n\u{1f3af} *Model accuracy ({n_preds} predictions):*\n\
             Brier score: `{brier:.4}` (market: `{market_brier:.4}`)\n\
             Skill vs market: `{skill:+.1}%`\n",
        ));
    }
    msg
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;

    #[test]
    fn test_format_subscribers_empty_and_counts() {
        assert!(format_subscribers(&[]).contains("No subscribers"));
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
        let out = format_subscribers(&rows);
        assert!(out.contains("1 active / 2 total"));
        assert!(out.contains("alice") && out.contains("`111`"));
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
    fn test_empty_views() {
        assert_eq!(format_open_bets(&[], false), "📭 No open bets");
        assert_eq!(format_open_bets(&[], true), "📭 No open bets");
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
            poly_url: None,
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
            poly_url: None,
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
            poly_url: None,
        };
        assert!(view.unrealized().is_none());
    }

    #[test]
    fn test_compact_format_contains_arrow() {
        let bet = make_bet("Will it rain?", BetSide::Yes, 5.0, 10.0, 0.5);
        let view = OpenBetView {
            bet: &bet,
            current_yes_price: Some(0.6),
            poly_url: None,
        };
        let output = format_open_bets(&[view], true);
        assert!(output.contains("📈")); // price up
        assert!(output.contains("Will it rain?"));
        assert!(output.contains("🔓 *Open Bets* (1)"));
    }

    #[test]
    fn test_full_format_contains_link() {
        let bet = make_bet("Will it rain?", BetSide::Yes, 5.0, 10.0, 0.5);
        let view = OpenBetView {
            bet: &bet,
            current_yes_price: Some(0.6),
            poly_url: Some("https://polymarket.com/event/rain".to_string()),
        };
        let output = format_open_bets(&[view], false);
        assert!(output.contains("[Will it rain?](https://polymarket.com/event/rain)"));
        assert!(output.contains("🤖")); // xgboost source
        assert!(output.contains("🔥")); // aggressive strategy
    }

    #[test]
    fn test_full_format_no_link_when_empty_url() {
        let bet = make_bet("Will it rain?", BetSide::Yes, 5.0, 10.0, 0.5);
        let view = OpenBetView {
            bet: &bet,
            current_yes_price: Some(0.6),
            poly_url: None,
        };
        let output = format_open_bets(&[view], false);
        assert!(output.contains("📋 Will it rain?"));
        assert!(!output.contains("]("));
    }

    #[test]
    fn test_question_special_chars_stripped() {
        let bet = make_bet("Will [Trump] win (2026)?", BetSide::Yes, 5.0, 10.0, 0.5);
        let view = OpenBetView {
            bet: &bet,
            current_yes_price: Some(0.6),
            poly_url: Some("https://example.com".to_string()),
        };
        let output = format_open_bets(&[view], false);
        // Brackets and parens stripped from question in link text
        assert!(output.contains("[Will Trump win 2026?]"));
    }

    #[test]
    fn test_multiple_bets_totals() {
        let bet1 = make_bet("Bet A", BetSide::Yes, 10.0, 20.0, 0.5);
        let bet2 = make_bet("Bet B", BetSide::No, 15.0, 30.0, 0.5);
        let views = vec![
            OpenBetView {
                bet: &bet1,
                current_yes_price: Some(0.6),
                poly_url: None,
            },
            OpenBetView {
                bet: &bet2,
                current_yes_price: Some(0.4),
                poly_url: None,
            },
        ];
        let output = format_open_bets(&views, true);
        assert!(output.contains("(2)"));
        assert!(output.contains("€25.00")); // total cost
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
        assert_eq!(link, "[alice](https://polymarket.com/profile/0xabc123)");
    }

    #[test]
    fn test_profile_link_strips_markdown_chars() {
        // Markdown-significant chars removed, not escaped.
        let link = profile_link("a[b](c)_d*e`f", "0xw");
        assert_eq!(link, "[abcdef](https://polymarket.com/profile/0xw)");
    }

    #[test]
    fn test_profile_link_empty_name_falls_back_to_wallet() {
        // Empty username must not yield empty link text.
        let link = profile_link("", "0xabcdef1234567890");
        assert_eq!(
            link,
            "[0xabcdef](https://polymarket.com/profile/0xabcdef1234567890)"
        );
    }

    #[test]
    fn test_profile_link_name_all_special_falls_back() {
        // All-strippable name also falls back.
        let link = profile_link("*_`*", "0xdeadbeef");
        assert_eq!(
            link,
            "[0xdeadbe](https://polymarket.com/profile/0xdeadbeef)"
        );
    }

    #[test]
    fn test_format_traders_name_is_profile_link() {
        let rows = vec![make_trader_row("alice", 520.0, 400.0, 9, 3, 85.2, 2)];
        let output = format_traders(&rows);
        assert!(
            output.contains("[alice](https://polymarket.com/profile/0xalicewallet)"),
            "trader name must be a profile link:\n{output}"
        );
        assert!(
            !output.contains("👤 *alice*"),
            "name must no longer be rendered as bold plain text"
        );
    }

    #[test]
    fn test_format_copy_stats_name_is_profile_link() {
        let rows = vec![make_trader_row("bob", 430.0, 350.0, 6, 2, 95.1, 1)];
        let data = make_copy_stats_data(rows);
        let output = format_copy_stats(&data);
        assert!(
            output.contains("[bob](https://polymarket.com/profile/0xbobwallet)"),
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
            "🎯 *Model Accuracy*\n\nNo resolved predictions yet."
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
            "🎯 *Model Accuracy*\n\n\
             📊 Predictions: 3\n\
             🤖 Model Brier: `0.1633` (lower = better)\n\
             📈 Market Brier: `0.2200`\n\
             ✅ Skill vs market: `+25.8%`\n\
             \n🤖 _xgboost_: `0.0650` (2) ✅ `+68.3%`\
             \n🧠 _llm_consensus_: `0.3600` (1) ❌ `-44.0%`\n\n\
             _Brier score: 0 = perfect, 0.25 = random_"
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
            "📊 *Daily Portfolio Report*\n\n\
             💰 Bankroll: `€1100.00`\n\
             📈 Starting: `€1000.00`\n\
             💵 Total PnL: `€+100.00`\n\
             📉 Total fees: `€4.50`\n\
             🎯 ROI: `+10.0%`\n\n\
             📋 *Stats:*\n\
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
        assert!(out.contains("ROI: `+0.0%`"));
        assert!(out.contains("Win rate: 0%"));
        assert!(out.ends_with(
            "\n🎯 *Model accuracy (12 predictions):*\n\
             Brier score: `0.2000` (market: `0.2500`)\n\
             Skill vs market: `+20.0%`\n"
        ));
    }
}
