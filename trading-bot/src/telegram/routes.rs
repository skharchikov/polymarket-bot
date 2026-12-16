//! Trading-bot routes: typed form of the `v1:` callback data.

use polymarket_common::telegram::{callback, cards};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Route {
    Home,
    Portfolio,
    Open {
        page: usize,
    },
    Bet {
        id: i32,
        expanded: bool,
        alert: bool,
    },
    Model,
    Health,
    Admin,
    Pause {
        strategy: String,
        confirm: bool,
    },
    Resume {
        strategy: String,
    },
    Subscribers,
}

impl Route {
    pub fn to_data(&self) -> String {
        match self {
            Route::Home => callback::encode(&["home"]),
            Route::Portfolio => callback::encode(&["pf"]),
            Route::Open { page } => callback::encode(&["open", &page.to_string()]),
            Route::Bet {
                id,
                expanded,
                alert,
            } => cards::bet_route_data(*id, *expanded, *alert),
            Route::Model => callback::encode(&["model"]),
            Route::Health => callback::encode(&["health"]),
            Route::Admin => callback::encode(&["admin"]),
            Route::Pause { strategy, confirm } => {
                if *confirm {
                    callback::encode(&["pause", strategy, "c"])
                } else {
                    callback::encode(&["pause", strategy])
                }
            }
            Route::Resume { strategy } => callback::encode(&["resume", strategy]),
            Route::Subscribers => callback::encode(&["subs"]),
        }
    }

    pub fn parse(data: &str) -> Option<Route> {
        let parts = callback::decode(data)?;
        match parts.as_slice() {
            ["home"] => Some(Route::Home),
            ["pf"] => Some(Route::Portfolio),
            ["open", p] => Some(Route::Open {
                page: p.parse().ok()?,
            }),
            ["bet", id] => Some(Route::Bet {
                id: id.parse().ok()?,
                expanded: false,
                alert: false,
            }),
            ["bet", id, "why"] => Some(Route::Bet {
                id: id.parse().ok()?,
                expanded: true,
                alert: false,
            }),
            ["bet", id, "a"] => Some(Route::Bet {
                id: id.parse().ok()?,
                expanded: false,
                alert: true,
            }),
            ["bet", id, "a", "why"] => Some(Route::Bet {
                id: id.parse().ok()?,
                expanded: true,
                alert: true,
            }),
            ["model"] => Some(Route::Model),
            ["health"] => Some(Route::Health),
            ["admin"] => Some(Route::Admin),
            ["pause", s] if !s.is_empty() => Some(Route::Pause {
                strategy: s.to_string(),
                confirm: false,
            }),
            ["pause", s, "c"] if !s.is_empty() => Some(Route::Pause {
                strategy: s.to_string(),
                confirm: true,
            }),
            ["resume", s] if !s.is_empty() => Some(Route::Resume {
                strategy: s.to_string(),
            }),
            ["subs"] => Some(Route::Subscribers),
            _ => None,
        }
    }

    pub fn is_owner_only(&self) -> bool {
        matches!(
            self,
            Route::Admin | Route::Pause { .. } | Route::Resume { .. } | Route::Subscribers
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all() -> Vec<Route> {
        vec![
            Route::Home,
            Route::Portfolio,
            Route::Open { page: 0 },
            Route::Open { page: 3 },
            Route::Bet {
                id: 42,
                expanded: false,
                alert: false,
            },
            Route::Bet {
                id: 42,
                expanded: true,
                alert: false,
            },
            Route::Bet {
                id: 42,
                expanded: false,
                alert: true,
            },
            Route::Bet {
                id: 42,
                expanded: true,
                alert: true,
            },
            Route::Model,
            Route::Health,
            Route::Admin,
            Route::Pause {
                strategy: "aggressive".into(),
                confirm: false,
            },
            Route::Pause {
                strategy: "aggressive".into(),
                confirm: true,
            },
            Route::Resume {
                strategy: "balanced".into(),
            },
            Route::Subscribers,
        ]
    }

    #[test]
    fn every_route_round_trips() {
        for r in all() {
            assert_eq!(Route::parse(&r.to_data()), Some(r.clone()), "{r:?}");
            assert!(r.to_data().len() <= 64);
        }
    }

    #[test]
    fn exact_encodings() {
        assert_eq!(
            Route::Bet {
                id: 7,
                expanded: true,
                alert: true
            }
            .to_data(),
            "v1:bet:7:a:why"
        );
        assert_eq!(
            Route::Bet {
                id: 7,
                expanded: false,
                alert: true
            }
            .to_data(),
            "v1:bet:7:a"
        );
        assert_eq!(
            Route::Bet {
                id: 7,
                expanded: true,
                alert: false,
            }
            .to_data(),
            "v1:bet:7:why"
        );
        assert_eq!(
            Route::Bet {
                id: 7,
                expanded: false,
                alert: false,
            }
            .to_data(),
            "v1:bet:7"
        );
        assert_eq!(
            Route::Pause {
                strategy: "x".into(),
                confirm: true
            }
            .to_data(),
            "v1:pause:x:c"
        );
        assert_eq!(Route::Portfolio.to_data(), "v1:pf");
        assert_eq!(Route::Subscribers.to_data(), "v1:subs");
    }

    #[test]
    fn bad_data_is_none() {
        for d in [
            "v1:bet:abc",
            "v1:nope",
            "home",
            "",
            "v1:open:x",
            "v1:pause",
            "v1:bet:1:zz",
        ] {
            assert_eq!(Route::parse(d), None, "{d}");
        }
    }

    #[test]
    fn owner_only_flags() {
        assert!(
            Route::Pause {
                strategy: "a".into(),
                confirm: false
            }
            .is_owner_only()
        );
        assert!(Route::Admin.is_owner_only());
        assert!(
            Route::Resume {
                strategy: "a".into()
            }
            .is_owner_only()
        );
        assert!(Route::Subscribers.is_owner_only());
        assert!(!Route::Open { page: 0 }.is_owner_only());
        assert!(!Route::Home.is_owner_only());
    }
}
