//! Copy-bot routes: typed form of the `v1:` callback data.

use polymarket_common::telegram::{callback, cards};

use crate::scanner::leaderboard_cache::Period;

/// Where a trader card was opened from; decides what `◀ Back` does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    Lb(Period),
    Followed,
    Digest,
}

impl Origin {
    /// Callback code: `ld|lm|la|f|g`.
    pub fn code(self) -> &'static str {
        match self {
            Origin::Lb(Period::Day) => "ld",
            Origin::Lb(Period::Month) => "lm",
            Origin::Lb(Period::All) => "la",
            Origin::Followed => "f",
            Origin::Digest => "g",
        }
    }

    pub fn from_code(code: &str) -> Option<Origin> {
        match code {
            "ld" => Some(Origin::Lb(Period::Day)),
            "lm" => Some(Origin::Lb(Period::Month)),
            "la" => Some(Origin::Lb(Period::All)),
            "f" => Some(Origin::Followed),
            "g" => Some(Origin::Digest),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Route {
    Home,
    Stats,
    Copies {
        page: usize,
    },
    Bet {
        id: i32,
        expanded: bool,
        /// Opened from a pushed alert card: no back row.
        alert: bool,
    },
    Traders,
    Leaderboard(Period),
    Trader {
        wallet: String,
        from: Origin,
    },
    Positions {
        wallet: String,
        from: Origin,
    },
    Follow {
        wallet: String,
        from: Origin,
    },
    Unfollow {
        wallet: String,
        from: Origin,
        confirm: bool,
    },
    Admin,
    Subscribers,
}

/// `0x` followed by 40 hex digits.
fn valid_wallet(w: &str) -> bool {
    w.len() == 42 && w.starts_with("0x") && w[2..].bytes().all(|b| b.is_ascii_hexdigit())
}

impl Route {
    pub fn to_data(&self) -> String {
        match self {
            Route::Home => callback::encode(&["home"]),
            Route::Stats => callback::encode(&["st"]),
            Route::Copies { page } => callback::encode(&["cp", &page.to_string()]),
            Route::Bet {
                id,
                expanded,
                alert,
            } => cards::bet_route_data(*id, *expanded, *alert),
            Route::Traders => callback::encode(&["trs"]),
            Route::Leaderboard(p) => callback::encode(&["lb", p.code()]),
            Route::Trader { wallet, from } => callback::encode(&["tr", wallet, from.code()]),
            Route::Positions { wallet, from } => callback::encode(&["pos", wallet, from.code()]),
            Route::Follow { wallet, from } => callback::encode(&["fo", wallet, from.code()]),
            Route::Unfollow {
                wallet,
                from,
                confirm,
            } => {
                if *confirm {
                    callback::encode(&["uf", wallet, from.code(), "c"])
                } else {
                    callback::encode(&["uf", wallet, from.code()])
                }
            }
            Route::Admin => callback::encode(&["admin"]),
            Route::Subscribers => callback::encode(&["subs"]),
        }
    }

    pub fn parse(data: &str) -> Option<Route> {
        let parts = callback::decode(data)?;
        match parts.as_slice() {
            ["home"] => Some(Route::Home),
            ["st"] => Some(Route::Stats),
            ["cp", p] => Some(Route::Copies {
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
            ["trs"] => Some(Route::Traders),
            ["lb", p] => Some(Route::Leaderboard(Period::from_code(p)?)),
            ["tr", w, o] if valid_wallet(w) => Some(Route::Trader {
                wallet: w.to_string(),
                from: Origin::from_code(o)?,
            }),
            ["pos", w, o] if valid_wallet(w) => Some(Route::Positions {
                wallet: w.to_string(),
                from: Origin::from_code(o)?,
            }),
            ["fo", w, o] if valid_wallet(w) => Some(Route::Follow {
                wallet: w.to_string(),
                from: Origin::from_code(o)?,
            }),
            ["uf", w, o] if valid_wallet(w) => Some(Route::Unfollow {
                wallet: w.to_string(),
                from: Origin::from_code(o)?,
                confirm: false,
            }),
            ["uf", w, o, "c"] if valid_wallet(w) => Some(Route::Unfollow {
                wallet: w.to_string(),
                from: Origin::from_code(o)?,
                confirm: true,
            }),
            ["admin"] => Some(Route::Admin),
            ["subs"] => Some(Route::Subscribers),
            _ => None,
        }
    }

    pub fn is_owner_only(&self) -> bool {
        matches!(
            self,
            Route::Follow { .. } | Route::Unfollow { .. } | Route::Admin | Route::Subscribers
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WALLET: &str = "0x1234567890abcdef1234567890abcdef12345678";

    fn all() -> Vec<Route> {
        let mut v = vec![
            Route::Home,
            Route::Stats,
            Route::Copies { page: 0 },
            Route::Copies { page: 3 },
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
            Route::Traders,
            Route::Admin,
            Route::Subscribers,
        ];
        for p in [Period::Day, Period::Month, Period::All] {
            v.push(Route::Leaderboard(p));
        }
        for from in [
            Origin::Lb(Period::Day),
            Origin::Lb(Period::Month),
            Origin::Lb(Period::All),
            Origin::Followed,
            Origin::Digest,
        ] {
            let wallet = WALLET.to_string();
            v.push(Route::Trader {
                wallet: wallet.clone(),
                from,
            });
            v.push(Route::Positions {
                wallet: wallet.clone(),
                from,
            });
            v.push(Route::Follow {
                wallet: wallet.clone(),
                from,
            });
            for confirm in [false, true] {
                v.push(Route::Unfollow {
                    wallet: wallet.clone(),
                    from,
                    confirm,
                });
            }
        }
        v
    }

    #[test]
    fn every_route_round_trips() {
        assert_eq!(WALLET.len(), 42);
        for r in all() {
            assert_eq!(Route::parse(&r.to_data()), Some(r.clone()), "{r:?}");
        }
    }

    #[test]
    fn longest_encoding_fits_64_bytes() {
        let longest = Route::Unfollow {
            wallet: WALLET.into(),
            from: Origin::Lb(Period::All),
            confirm: true,
        }
        .to_data();
        assert_eq!(longest, format!("v1:uf:{WALLET}:la:c"));
        assert!(longest.len() <= 64, "{}", longest.len());
        for r in all() {
            assert!(r.to_data().len() <= 64, "{r:?}");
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
        assert_eq!(Route::Stats.to_data(), "v1:st");
        assert_eq!(Route::Traders.to_data(), "v1:trs");
        assert_eq!(Route::Copies { page: 2 }.to_data(), "v1:cp:2");
        assert_eq!(Route::Leaderboard(Period::Month).to_data(), "v1:lb:m");
        assert_eq!(
            Route::Trader {
                wallet: WALLET.into(),
                from: Origin::Followed
            }
            .to_data(),
            "v1:tr:0x1234567890abcdef1234567890abcdef12345678:f"
        );
        assert_eq!(
            Route::Follow {
                wallet: WALLET.into(),
                from: Origin::Digest
            }
            .to_data(),
            format!("v1:fo:{WALLET}:g")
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
    }

    #[test]
    fn bad_data_is_none() {
        for d in [
            "v1:nope",
            "home",
            "",
            "v1:cp:x",
            "v1:lb:z",
            "v1:tr:0x1234567890abcdef1234567890abcdef12345678",
            "v1:tr:0x1234567890abcdef1234567890abcdef12345678:zz",
            "v1:tr::f",
            "v1:tr:0xnothex:f",
            "v1:uf:0xzz34567890abcdef1234567890abcdef12345678:f:c",
            "v1:uf:0x1234567890abcdef1234567890abcdef12345678:f:x",
            "v1:bet:1:zz",
        ] {
            assert_eq!(Route::parse(d), None, "{d}");
        }
    }

    #[test]
    fn owner_only_set() {
        let w = || WALLET.to_string();
        let from = Origin::Followed;
        assert!(
            Route::Unfollow {
                wallet: w(),
                from,
                confirm: false
            }
            .is_owner_only()
        );
        assert!(
            Route::Unfollow {
                wallet: w(),
                from,
                confirm: true
            }
            .is_owner_only()
        );
        assert!(Route::Follow { wallet: w(), from }.is_owner_only());
        assert!(Route::Admin.is_owner_only());
        assert!(Route::Subscribers.is_owner_only());
        for r in [
            Route::Home,
            Route::Stats,
            Route::Traders,
            Route::Copies { page: 0 },
            Route::Leaderboard(Period::Day),
            Route::Trader { wallet: w(), from },
            Route::Positions { wallet: w(), from },
        ] {
            assert!(!r.is_owner_only(), "{r:?}");
        }
    }
}
