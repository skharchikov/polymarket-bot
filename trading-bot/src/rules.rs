//! Entry rules shared by every bet path (model-first scan, news/LLM scan,
//! WebSocket alerts). Pure functions: no I/O, so each rule is tested directly.

use std::collections::HashSet;

use chrono::{DateTime, Duration, Utc};

use crate::data::models::GammaMarket;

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

fn expires_within(end_date: Option<&str>, max_days: i64, now: DateTime<Utc>) -> bool {
    let Some(end) = end_date.and_then(|s| s.parse::<DateTime<Utc>>().ok()) else {
        return false;
    };
    end > now && end <= now + Duration::days(max_days)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::models::GammaMarket;
    use chrono::{DateTime, Duration, Utc};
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
}
