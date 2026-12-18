//! Entry rules shared by every bet path (model-first scan, news/LLM scan,
//! WebSocket alerts). Pure functions: no I/O, so each rule is tested directly.

use std::collections::HashSet;

use chrono::{DateTime, Duration, Utc};

use polymarket_common::data::models::GammaMarket;
use polymarket_common::pricing::kelly::fractional_kelly;
use polymarket_common::storage::portfolio::BetSide;

/// Static market-eligibility thresholds (see `AppConfig::market_filter`).
#[derive(Debug, Clone, PartialEq)]
pub struct MarketFilterParams {
    pub min_volume: f64,
    pub max_days_to_expiry: i64,
    pub min_price: f64,
    pub max_price: f64,
    pub block_sports: bool,
}

/// Markets and events to skip. What goes in here differs per path: the scan
/// includes recently rejected markets, WebSocket alerts do not.
#[derive(Debug, Clone, Default)]
pub struct SkipSet {
    pub market_ids: HashSet<String>,
    pub event_slugs: HashSet<String>,
}

/// Why a market was filtered out. Variants are in check order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MarketReject {
    NotBinary,
    LowVolume,
    NoYesToken,
    OutsideExpiryWindow,
    Skipped,
    EventHeld,
    Sports,
    PriceOutOfBand,
}

/// Check a market against every eligibility rule; returns the first failing one.
pub fn check_market(
    m: &GammaMarket,
    p: &MarketFilterParams,
    skip: &SkipSet,
    now: DateTime<Utc>,
) -> Result<(), MarketReject> {
    if !m.is_binary() {
        return Err(MarketReject::NotBinary);
    }
    if m.volume_num < p.min_volume {
        return Err(MarketReject::LowVolume);
    }
    if m.yes_token_id().is_none() {
        return Err(MarketReject::NoYesToken);
    }
    if !expires_within(m.end_date.as_deref(), p.max_days_to_expiry, now) {
        return Err(MarketReject::OutsideExpiryWindow);
    }
    if skip.market_ids.contains(&m.market_id) {
        return Err(MarketReject::Skipped);
    }
    if m.event_slug().is_some_and(|s| skip.event_slugs.contains(s)) {
        return Err(MarketReject::EventHeld);
    }
    if p.block_sports && m.is_sports_or_esports() {
        return Err(MarketReject::Sports);
    }
    let price = m.yes_price().unwrap_or(0.0);
    if !(price > p.min_price && price < p.max_price) {
        return Err(MarketReject::PriceOutOfBand);
    }
    Ok(())
}

/// Per-path signal thresholds (see `AppConfig::{model_gate, news_gate, ws_gate}`).
#[derive(Debug, Clone, PartialEq)]
pub struct GateParams {
    pub min_effective_edge: f64,
    pub min_kelly: f64,
    pub min_confidence: f64,
    /// Reject YES-side signals (ADR 009: XGBoost only).
    pub block_yes: bool,
    pub min_bet_price: f64,
}

/// A priced estimate for the side we would bet on.
#[derive(Debug, Clone)]
pub struct GateInput {
    pub side: BetSide,
    pub edge: f64,
    pub bet_price: f64,
    pub bet_prob: f64,
    pub confidence: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Gated {
    pub kelly_size: f64,
    pub effective_edge: f64,
}

/// Rejection with the reason text persisted to `rejected_signals`.
#[derive(Debug, Clone, PartialEq)]
pub struct GateReject {
    pub reason: String,
}

/// Decide whether an estimate is good enough to bet on.
/// Checks, in order: effective edge, Kelly size, confidence, YES block, entry price.
pub fn gate(i: &GateInput, p: &GateParams) -> Result<Gated, GateReject> {
    let kelly_size = fractional_kelly(i.bet_prob, i.bet_price, 1.0);
    let effective_edge = i.edge * i.confidence;
    let reject = |reason: String| Err(GateReject { reason });

    if effective_edge < p.min_effective_edge {
        return reject(format!(
            "edge {:.1}% < {:.1}%",
            effective_edge * 100.0,
            p.min_effective_edge * 100.0
        ));
    }
    if kelly_size <= p.min_kelly {
        return reject(format!("kelly {:.3} < {:.3}", kelly_size, p.min_kelly));
    }
    if i.confidence < p.min_confidence {
        return reject(format!(
            "conf {:.0}% < {:.0}%",
            i.confidence * 100.0,
            p.min_confidence * 100.0
        ));
    }
    if p.block_yes && i.side == BetSide::Yes {
        return reject("xgboost_yes_blocked".to_string());
    }
    if i.bet_price < p.min_bet_price {
        return reject(format!(
            "bet_price {:.0}c < {:.0}c",
            i.bet_price * 100.0,
            p.min_bet_price * 100.0
        ));
    }
    Ok(Gated {
        kelly_size,
        effective_edge,
    })
}

fn expires_within(end_date: Option<&str>, max_days: i64, now: DateTime<Utc>) -> bool {
    let Some(end) = end_date.and_then(|s| s.parse::<DateTime<Utc>>().ok()) else {
        return false;
    };
    end > now && end <= now + Duration::days(max_days)
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{DateTime, Duration, Utc};
    use polymarket_common::data::models::GammaMarket;
    use serde_json::json;
    use std::collections::HashSet;

    fn now() -> DateTime<Utc> {
        "2026-12-16T12:00:00Z".parse().unwrap()
    }

    fn base_json() -> serde_json::Value {
        json!({
            "id": "m1",
            "question": "Will X happen?",
            "outcomes": "[\"Yes\",\"No\"]",
            "clobTokenIds": "[\"t1\",\"t2\"]",
            "outcomePrices": "[\"0.40\",\"0.60\"]",
            "volumeNum": 5000.0,
            "endDate": (now() + Duration::days(5)).to_rfc3339(),
            "events": [{"slug": "ev"}]
        })
    }

    fn market(v: serde_json::Value) -> GammaMarket {
        serde_json::from_value(v).unwrap()
    }

    fn with(key: &str, val: serde_json::Value) -> GammaMarket {
        let mut v = base_json();
        v[key] = val;
        market(v)
    }

    fn params() -> MarketFilterParams {
        MarketFilterParams {
            min_volume: 1000.0,
            max_days_to_expiry: 14,
            min_price: 0.03,
            max_price: 0.97,
            block_sports: true,
        }
    }

    fn check(m: &GammaMarket) -> Result<(), MarketReject> {
        check_market(m, &params(), &SkipSet::default(), now())
    }

    #[test]
    fn passes_base_market() {
        assert_eq!(check(&market(base_json())), Ok(()));
    }

    #[test]
    fn multi_outcome_is_not_binary() {
        let m = with("outcomes", json!("[\"A\",\"B\",\"C\"]"));
        assert_eq!(check(&m), Err(MarketReject::NotBinary));
    }

    #[test]
    fn low_volume() {
        let m = with("volumeNum", json!(999.0));
        assert_eq!(check(&m), Err(MarketReject::LowVolume));
    }

    #[test]
    fn missing_end_date_is_outside_window() {
        let mut v = base_json();
        v.as_object_mut().unwrap().remove("endDate");
        assert_eq!(check(&market(v)), Err(MarketReject::OutsideExpiryWindow));
    }

    #[test]
    fn end_date_past_is_outside_window() {
        let m = with("endDate", json!((now() - Duration::hours(1)).to_rfc3339()));
        assert_eq!(check(&m), Err(MarketReject::OutsideExpiryWindow));
    }

    #[test]
    fn end_date_beyond_max_days_is_outside_window() {
        let m = with("endDate", json!((now() + Duration::days(15)).to_rfc3339()));
        assert_eq!(check(&m), Err(MarketReject::OutsideExpiryWindow));
    }

    #[test]
    fn skipped_market_id() {
        let skip = SkipSet {
            market_ids: HashSet::from(["m1".to_string()]),
            ..Default::default()
        };
        let r = check_market(&market(base_json()), &params(), &skip, now());
        assert_eq!(r, Err(MarketReject::Skipped));
    }

    #[test]
    fn held_event_slug() {
        let skip = SkipSet {
            event_slugs: HashSet::from(["ev".to_string()]),
            ..Default::default()
        };
        let r = check_market(&market(base_json()), &params(), &skip, now());
        assert_eq!(r, Err(MarketReject::EventHeld));
    }

    #[test]
    fn no_events_never_event_held() {
        let skip = SkipSet {
            event_slugs: HashSet::from(["ev".to_string()]),
            ..Default::default()
        };
        let m = with("events", json!([]));
        assert_eq!(check_market(&m, &params(), &skip, now()), Ok(()));
    }

    #[test]
    fn sports_blocked() {
        let m = with("question", json!("Lakers vs. Celtics"));
        assert_eq!(check(&m), Err(MarketReject::Sports));
    }

    #[test]
    fn sports_allowed_when_flag_off() {
        let m = with("question", json!("Lakers vs. Celtics"));
        let p = MarketFilterParams {
            block_sports: false,
            ..params()
        };
        assert_eq!(check_market(&m, &p, &SkipSet::default(), now()), Ok(()));
    }

    #[test]
    fn price_below_band() {
        let m = with("outcomePrices", json!("[\"0.02\",\"0.98\"]"));
        assert_eq!(check(&m), Err(MarketReject::PriceOutOfBand));
    }

    #[test]
    fn price_above_band() {
        let m = with("outcomePrices", json!("[\"0.98\",\"0.02\"]"));
        assert_eq!(check(&m), Err(MarketReject::PriceOutOfBand));
    }

    #[test]
    fn missing_yes_price_is_out_of_band() {
        let mut v = base_json();
        v.as_object_mut().unwrap().remove("outcomePrices");
        assert_eq!(check(&market(v)), Err(MarketReject::PriceOutOfBand));
    }

    #[test]
    fn first_failing_rule_wins() {
        let mut v = base_json();
        v["volumeNum"] = json!(10.0);
        v["question"] = json!("Lakers vs. Celtics");
        assert_eq!(check(&market(v)), Err(MarketReject::LowVolume));
    }

    #[test]
    fn ws_skip_set_ignores_recent_rejections() {
        // WS skip set holds only resolved ids + held events; a market rejected
        // a few hours ago is not in it, so it passes.
        let ws_skip = SkipSet {
            market_ids: HashSet::from(["resolved-1".to_string()]),
            event_slugs: HashSet::from(["other-ev".to_string()]),
        };
        let m = market(base_json());
        assert_eq!(check_market(&m, &params(), &ws_skip, now()), Ok(()));
        // The scan skip set also contains recently rejected ids → blocked.
        let scan_skip = SkipSet {
            market_ids: HashSet::from(["resolved-1".to_string(), "m1".to_string()]),
            event_slugs: HashSet::new(),
        };
        assert_eq!(
            check_market(&m, &params(), &scan_skip, now()),
            Err(MarketReject::Skipped)
        );
    }

    // ---- signal gate ----

    fn model_gate() -> GateParams {
        GateParams {
            min_effective_edge: 0.02,
            min_kelly: 0.02,
            min_confidence: 0.25,
            block_yes: true,
            min_bet_price: 0.15,
        }
    }

    fn no_input() -> GateInput {
        GateInput {
            side: BetSide::No,
            edge: 0.20,
            bet_price: 0.50,
            bet_prob: 0.70,
            confidence: 0.60,
        }
    }

    fn reason(r: Result<Gated, GateReject>) -> String {
        r.expect_err("expected rejection").reason
    }

    #[test]
    fn gate_passes_and_returns_kelly() {
        let g = gate(&no_input(), &model_gate()).unwrap();
        assert_eq!(g.kelly_size, fractional_kelly(0.70, 0.50, 1.0));
        assert_eq!(g.effective_edge, 0.20 * 0.60);
    }

    #[test]
    fn gate_edge_reason() {
        let i = GateInput {
            confidence: 0.05,
            ..no_input()
        };
        // conf 0.05 also fails the conf rule; edge is checked first.
        assert_eq!(reason(gate(&i, &model_gate())), "edge 1.0% < 2.0%");
    }

    #[test]
    fn gate_kelly_reason() {
        let p = GateParams {
            min_effective_edge: 0.0,
            min_kelly: 0.05,
            ..model_gate()
        };
        let i = GateInput {
            bet_prob: 0.52,
            bet_price: 0.50,
            edge: 0.02,
            confidence: 1.0,
            ..no_input()
        };
        assert_eq!(reason(gate(&i, &p)), "kelly 0.040 < 0.050");
    }

    #[test]
    fn gate_conf_reason() {
        let i = GateInput {
            confidence: 0.20,
            edge: 0.40,
            ..no_input()
        };
        assert_eq!(reason(gate(&i, &model_gate())), "conf 20% < 25%");
    }

    #[test]
    fn gate_yes_blocked() {
        let i = GateInput {
            side: BetSide::Yes,
            ..no_input()
        };
        assert_eq!(reason(gate(&i, &model_gate())), "xgboost_yes_blocked");
        let p = GateParams {
            block_yes: false,
            ..model_gate()
        };
        assert!(gate(&i, &p).is_ok());
    }

    #[test]
    fn gate_bet_price_reason() {
        let i = GateInput {
            bet_price: 0.10,
            bet_prob: 0.40,
            edge: 0.30,
            ..no_input()
        };
        assert_eq!(reason(gate(&i, &model_gate())), "bet_price 10c < 15c");
    }

    #[test]
    fn gate_edge_at_min_passes() {
        let p = GateParams {
            min_effective_edge: 0.125,
            ..model_gate()
        };
        let i = GateInput {
            edge: 0.25,
            confidence: 0.5,
            ..no_input()
        };
        assert!(gate(&i, &p).is_ok());
    }

    #[test]
    fn gate_kelly_at_min_rejected() {
        let p = GateParams {
            min_effective_edge: 0.0,
            min_kelly: 0.25,
            ..model_gate()
        };
        let i = GateInput {
            bet_prob: 0.625,
            bet_price: 0.5,
            ..no_input()
        };
        assert_eq!(reason(gate(&i, &p)), "kelly 0.250 < 0.250");
    }

    #[test]
    fn gate_bet_price_at_min_passes() {
        let i = GateInput {
            bet_price: 0.15,
            bet_prob: 0.45,
            edge: 0.30,
            ..no_input()
        };
        assert!(gate(&i, &model_gate()).is_ok());
    }

    #[test]
    fn gate_order_edge_before_yes() {
        let i = GateInput {
            side: BetSide::Yes,
            confidence: 0.05,
            ..no_input()
        };
        assert_eq!(reason(gate(&i, &model_gate())), "edge 1.0% < 2.0%");
    }
}
