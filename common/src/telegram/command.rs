//! Text built from a bot's command enum, which derives strum's `EnumMessage`
//! (the description) and `IntoStaticStr` (the name as typed).

use strum::EnumMessage;

/// `(command, description)` pairs for Telegram's `/` menu.
/// Telegram rejects an empty description, so a missing one falls back to the name.
pub fn menu<C>(commands: impl IntoIterator<Item = C>) -> Vec<(&'static str, &'static str)>
where
    C: EnumMessage + Into<&'static str>,
{
    commands
        .into_iter()
        .map(|c| {
            let description = c.get_message();
            let name = c.into();
            (name, description.unwrap_or(name))
        })
        .collect()
}

/// `"/stats, /open"`: the commands as a user types them.
pub fn slash_list<C: Into<&'static str>>(commands: impl IntoIterator<Item = C>) -> String {
    commands
        .into_iter()
        .map(|c| format!("/{}", c.into()))
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(strum::EnumMessage, strum::IntoStaticStr)]
    #[strum(serialize_all = "lowercase")]
    enum Cmd {
        #[strum(message = "Portfolio")]
        Stats,
        Bare,
    }

    #[test]
    fn menu_pairs_names_with_descriptions() {
        assert_eq!(
            menu([Cmd::Stats, Cmd::Bare]),
            [("stats", "Portfolio"), ("bare", "bare")]
        );
    }

    #[test]
    fn slash_list_joins_commands() {
        assert_eq!(slash_list([Cmd::Stats, Cmd::Bare]), "/stats, /bare");
    }
}
