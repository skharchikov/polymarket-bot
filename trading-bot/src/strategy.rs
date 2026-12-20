use std::str::FromStr;

use anyhow::{Result, anyhow};

use crate::scanner::signal::Signal;
pub use polymarket_common::format::{source_icon, strategy_label};
use polymarket_common::pricing::kelly::fractional_kelly;
use polymarket_common::signal::SignalSource;

/// A strategy profile with its own risk parameters and bankroll.
#[derive(Debug, Clone)]
pub struct StrategyProfile {
    pub name: String,
    pub kelly_fraction: f64,
    pub min_effective_edge: f64,
    pub min_confidence: f64,
    pub max_signals_per_day: usize,
    pub min_bet: f64,
}

/// A signal accepted by a strategy, with strategy-specific sizing.
pub struct AcceptedSignal {
    pub kelly_size: f64,
}

/// Default parameters of a named strategy.
struct Preset {
    name: &'static str,
    kelly_fraction: f64,
    min_effective_edge: f64,
    min_confidence: f64,
    max_signals_per_day: usize,
    min_bet: f64,
}

/// Every known strategy. Adding one is a row here (plus its emoji in
/// `polymarket_common::format::strategy_label`); each parameter can be
/// overridden with `<NAME>_KELLY_FRACTION`, `_MIN_EDGE`, `_MIN_CONFIDENCE`,
/// `_MAX_SIGNALS`, `_MIN_BET`.
const PRESETS: &[Preset] = &[
    Preset {
        name: "aggressive",
        kelly_fraction: 0.50,
        min_effective_edge: 0.05,
        min_confidence: 0.40,
        max_signals_per_day: 10,
        min_bet: 5.0,
    },
    Preset {
        name: "balanced",
        kelly_fraction: 0.25,
        min_effective_edge: 0.06,
        min_confidence: 0.40,
        max_signals_per_day: 5,
        min_bet: 5.0,
    },
    Preset {
        name: "conservative",
        kelly_fraction: 0.15,
        min_effective_edge: 0.08,
        min_confidence: 0.50,
        max_signals_per_day: 3,
        min_bet: 15.0,
    },
];

/// `env("{prefix}_{param}")` parsed, or `default` when unset or blank.
fn env_or<T: FromStr>(
    env: &impl Fn(&str) -> Option<String>,
    prefix: &str,
    param: &str,
    default: T,
) -> Result<T>
where
    T::Err: std::fmt::Display,
{
    let key = format!("{prefix}_{param}");
    match env(&key).filter(|v| !v.trim().is_empty()) {
        None => Ok(default),
        Some(v) => v
            .trim()
            .parse()
            .map_err(|e| anyhow!("invalid {key}={v:?}: {e}")),
    }
}

impl StrategyProfile {
    /// Build the strategies named in `names` (comma-separated, any case)
    /// from [`PRESETS`], applying `<NAME>_<PARAM>` overrides from `env`
    /// (e.g. `AGGRESSIVE_MIN_EDGE`). Unknown names are skipped; if none are
    /// valid, falls back to `aggressive`. A malformed override is an error.
    pub fn load(names: &str, env: impl Fn(&str) -> Option<String>) -> Result<Vec<Self>> {
        let mut profiles = Vec::new();
        for name in names.split(',').map(|s| s.trim().to_lowercase()) {
            match Self::from_preset(&name, &env)? {
                Some(p) => profiles.push(p),
                None => tracing::warn!(name = %name, "Unknown strategy, skipping"),
            }
        }
        if profiles.is_empty() {
            tracing::warn!("No valid strategies configured, defaulting to aggressive");
            profiles.extend(Self::from_preset("aggressive", &env)?);
        }
        for p in &profiles {
            tracing::info!(
                strategy = %p.name,
                kelly_fraction = p.kelly_fraction,
                min_edge = format!("{:.1}%", p.min_effective_edge * 100.0),
                min_confidence = format!("{:.0}%", p.min_confidence * 100.0),
                max_signals = p.max_signals_per_day,
                min_bet = p.min_bet,
                "Strategy loaded",
            );
        }
        Ok(profiles)
    }

    /// The process-environment version of [`Self::load`].
    pub fn load_from_env(names: &str) -> Result<Vec<Self>> {
        Self::load(names, |k| std::env::var(k).ok())
    }

    fn from_preset(name: &str, env: &impl Fn(&str) -> Option<String>) -> Result<Option<Self>> {
        let Some(p) = PRESETS.iter().find(|p| p.name == name) else {
            return Ok(None);
        };
        let prefix = name.to_uppercase();
        Ok(Some(Self {
            name: name.to_string(),
            kelly_fraction: env_or(env, &prefix, "KELLY_FRACTION", p.kelly_fraction)?,
            min_effective_edge: env_or(env, &prefix, "MIN_EDGE", p.min_effective_edge)?,
            min_confidence: env_or(env, &prefix, "MIN_CONFIDENCE", p.min_confidence)?,
            max_signals_per_day: env_or(env, &prefix, "MAX_SIGNALS", p.max_signals_per_day)?,
            min_bet: env_or(env, &prefix, "MIN_BET", p.min_bet)?,
        }))
    }

    /// Evaluate a signal against this strategy's thresholds.
    /// Returns Some with strategy-specific kelly size if accepted, None if rejected.
    /// XGBoost signals get 50% lower thresholds (trust the model).
    pub fn evaluate(&self, signal: &Signal) -> Option<AcceptedSignal> {
        let effective_edge = signal.edge * signal.confidence;

        // XGBoost signals: halve the edge/confidence gates
        let (min_edge, min_conf) = if signal.source == SignalSource::XgBoost {
            (self.min_effective_edge * 0.5, self.min_confidence * 0.7)
        } else {
            (self.min_effective_edge, self.min_confidence)
        };

        if effective_edge < min_edge {
            return None;
        }
        if signal.confidence < min_conf {
            return None;
        }

        let kelly = fractional_kelly(
            signal.estimated_prob,
            signal.current_price,
            self.kelly_fraction,
        );
        if kelly < 0.01 {
            return None;
        }

        // Terminal risk scaling: reduce position size for long-dated bets.
        // Data shows >7d bets have 19% WR (-€7.33/bet avg), 1-3d is the sweet spot.
        // Full size at ≤3d, scaled down for longer-dated bets.
        let terminal_scale = if signal.days_to_expiry <= 3.0 {
            1.0
        } else {
            (3.0 / signal.days_to_expiry).sqrt().clamp(0.2, 1.0)
        };
        let scaled_kelly = kelly * terminal_scale;

        Some(AcceptedSignal {
            kelly_size: scaled_kelly,
        })
    }

    pub fn label(&self) -> &str {
        strategy_label(&self.name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use polymarket_common::storage::portfolio::{BetContext, BetSide};

    fn test_signal(edge: f64, confidence: f64, price: f64, prob: f64) -> Signal {
        Signal {
            market_id: "test".into(),
            question: "Test?".into(),
            side: BetSide::Yes,
            current_price: price,
            estimated_prob: prob,
            confidence,
            edge,
            kelly_size: 0.0,
            reasoning: "test".into(),
            end_date: None,
            volume: 1000.0,
            polymarket_url: String::new(),
            prior: price,
            combined_lr: 1.0,
            news_matched_count: 0,
            source: SignalSource::LlmConsensus,
            days_to_expiry: 7.0,
            event_slug: None,
            context: BetContext::default(),
            features: None,
        }
    }

    fn make_strategy(
        name: &str,
        kelly: f64,
        edge: f64,
        conf: f64,
        signals: usize,
        min_bet: f64,
    ) -> StrategyProfile {
        StrategyProfile {
            name: name.into(),
            kelly_fraction: kelly,
            min_effective_edge: edge,
            min_confidence: conf,
            max_signals_per_day: signals,
            min_bet,
        }
    }

    fn aggressive() -> StrategyProfile {
        make_strategy("aggressive", 0.50, 0.05, 0.40, 10, 5.0)
    }
    fn balanced() -> StrategyProfile {
        make_strategy("balanced", 0.25, 0.06, 0.40, 5, 5.0)
    }
    fn conservative() -> StrategyProfile {
        make_strategy("conservative", 0.15, 0.08, 0.50, 3, 15.0)
    }

    #[test]
    fn test_aggressive_accepts_low_edge() {
        let s = aggressive();
        let signal = test_signal(0.10, 0.55, 0.50, 0.60);
        // effective_edge = 0.10 * 0.55 = 0.055 >= 0.05 ✓
        assert!(s.evaluate(&signal).is_some());
    }

    #[test]
    fn test_conservative_rejects_low_edge() {
        let s = conservative();
        let signal = test_signal(0.05, 0.45, 0.50, 0.55);
        // effective_edge = 0.05 * 0.45 = 0.0225 < 0.08 ✗
        assert!(s.evaluate(&signal).is_none());
    }

    #[test]
    fn test_conservative_rejects_low_confidence() {
        let s = conservative();
        let signal = test_signal(0.20, 0.35, 0.50, 0.70);
        // effective_edge = 0.07 >= 0.08? no → reject (also conf 0.35 < 0.50 ✗)
        assert!(s.evaluate(&signal).is_none());
    }

    #[test]
    fn test_conservative_accepts_strong_signal() {
        let s = conservative();
        let signal = test_signal(0.20, 0.60, 0.50, 0.70);
        // effective_edge = 0.12 >= 0.08 ✓, confidence 0.60 >= 0.50 ✓
        assert!(s.evaluate(&signal).is_some());
    }

    #[test]
    fn test_aggressive_kelly_larger_than_conservative() {
        let signal = test_signal(0.20, 0.80, 0.50, 0.70);
        let agg = aggressive().evaluate(&signal).unwrap();
        let con = conservative().evaluate(&signal).unwrap();
        assert!(
            agg.kelly_size > con.kelly_size,
            "aggressive kelly {} should be > conservative {}",
            agg.kelly_size,
            con.kelly_size,
        );
    }

    fn no_env(_: &str) -> Option<String> {
        None
    }

    fn env_of(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let m: std::collections::HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |k: &str| m.get(k).cloned()
    }

    #[test]
    fn test_load_parses() {
        let profiles = StrategyProfile::load("aggressive, conservative", no_env).unwrap();
        assert_eq!(profiles.len(), 2);
        assert_eq!(profiles[0].name, "aggressive");
        assert_eq!(profiles[1].name, "conservative");
    }

    #[test]
    fn test_load_unknown_fallback() {
        let profiles = StrategyProfile::load("invalid", no_env).unwrap();
        assert_eq!(profiles.len(), 1); // falls back to aggressive
        assert_eq!(profiles[0].name, "aggressive");
    }

    #[test]
    fn test_load_single_strategy() {
        let profiles = StrategyProfile::load("balanced", no_env).unwrap();
        assert_eq!(profiles.len(), 1);
        assert_eq!(profiles[0].name, "balanced");
    }

    #[test]
    fn test_load_trims_whitespace() {
        let profiles = StrategyProfile::load("  Aggressive , BALANCED  ", no_env).unwrap();
        assert_eq!(profiles.len(), 2);
        assert_eq!(profiles[0].name, "aggressive");
        assert_eq!(profiles[1].name, "balanced");
    }

    #[test]
    fn test_preset_defaults_unchanged() {
        let p = StrategyProfile::load("aggressive,balanced,conservative", no_env).unwrap();
        let got: Vec<(f64, f64, f64, usize, f64)> = p
            .iter()
            .map(|s| {
                (
                    s.kelly_fraction,
                    s.min_effective_edge,
                    s.min_confidence,
                    s.max_signals_per_day,
                    s.min_bet,
                )
            })
            .collect();
        assert_eq!(
            got,
            vec![
                (0.50, 0.05, 0.40, 10, 5.0),
                (0.25, 0.06, 0.40, 5, 5.0),
                (0.15, 0.08, 0.50, 3, 15.0),
            ]
        );
    }

    #[test]
    fn test_env_override_applies() {
        let env = env_of(&[
            ("AGGRESSIVE_MIN_EDGE", "0.02"),
            ("AGGRESSIVE_MAX_SIGNALS", "30"),
            ("CONSERVATIVE_MIN_BET", "20"),
        ]);
        let p = StrategyProfile::load("aggressive,conservative", env).unwrap();
        assert_eq!(p[0].min_effective_edge, 0.02);
        assert_eq!(p[0].max_signals_per_day, 30);
        assert_eq!(p[0].kelly_fraction, 0.50);
        assert_eq!(p[1].min_bet, 20.0);
    }

    #[test]
    fn test_env_override_rejects_garbage() {
        let env = env_of(&[("BALANCED_KELLY_FRACTION", "half")]);
        let err = StrategyProfile::load("balanced", env).unwrap_err();
        assert!(format!("{err:#}").contains("BALANCED_KELLY_FRACTION"));
    }

    #[test]
    fn test_blank_env_override_uses_preset() {
        for blank in ["", "  "] {
            let pairs = [("BALANCED_MIN_EDGE", blank)];
            let profiles = StrategyProfile::load("balanced", env_of(&pairs)).unwrap();
            assert_eq!(profiles[0].min_effective_edge, 0.06);
        }
    }

    #[test]
    fn test_evaluate_no_edge_rejects() {
        let s = aggressive();
        let signal = test_signal(0.0, 0.80, 0.50, 0.50);
        assert!(s.evaluate(&signal).is_none());
    }

    #[test]
    fn test_evaluate_kelly_too_small_rejects() {
        let s = aggressive();
        let signal = test_signal(0.005, 0.80, 0.50, 0.505);
        assert!(s.evaluate(&signal).is_none());
    }

    #[test]
    fn test_balanced_thresholds() {
        let s = balanced();
        // effective_edge = 0.10 * 0.55 = 0.055 < 0.06 → reject
        let weak = test_signal(0.10, 0.55, 0.50, 0.60);
        assert!(s.evaluate(&weak).is_none());

        // effective_edge = 0.20 * 0.55 = 0.11 >= 0.06, conf 0.55 >= 0.40 → accept
        let strong = test_signal(0.20, 0.55, 0.50, 0.70);
        assert!(s.evaluate(&strong).is_some());
    }

    #[test]
    fn test_label() {
        assert_eq!(aggressive().label(), "🔥");
        assert_eq!(balanced().label(), "⚖️");
        assert_eq!(conservative().label(), "🛡️");
    }
}
