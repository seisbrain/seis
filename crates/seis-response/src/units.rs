//! Physical units of a response's input, as ObsPy maps them for evalresp
//! (``Response._call_eval_resp_for_frequencies``, ``get_unit_mapping``).

/// The motion a kinematic unit measures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Motion {
    /// Displacement (strain counts as displacement, as in evalresp).
    Displacement,
    /// Velocity.
    Velocity,
    /// Acceleration.
    Acceleration,
}

impl Motion {
    /// The number of time derivatives of displacement (0, 1 or 2).
    #[must_use]
    pub fn order(self) -> i32 {
        match self {
            Self::Displacement => 0,
            Self::Velocity => 1,
            Self::Acceleration => 2,
        }
    }
}

/// What a unit is, for unit conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnitKind {
    /// Displacement, velocity or acceleration (convertible).
    Motion(Motion),
    /// The numbers of a digitizer.
    Counts,
    /// Another known non-kinematic unit: volts, tesla or pressure.
    Other,
    /// A unit ObsPy does not know (or none).
    Unknown,
}

/// A parsed unit: its kind and the factor to SI (``CM/S``: 100).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Unit {
    /// Displacement, velocity, acceleration or another kind.
    pub kind: UnitKind,
    /// How many of it make one of m, m/s or m/s² (1e2 for cm, 1e9 for nm);
    /// 1 for other units.
    pub scale: f64,
    /// Whether it is of motion of the ground: not of strain.
    pub ground: bool,
}

impl Default for Unit {
    fn default() -> Self {
        Self {
            kind: UnitKind::Unknown,
            scale: 1.0,
            ground: false,
        }
    }
}

/// What a length, or one per second or per second squared, is, and how many
/// of it make one of m, m/s or m/s²; `None` for other names. In any case and
/// spelling: ``NM/S``, ``cm/(s**2)``, ``um s^-1``, ``millimeters/sec/sec``.
fn length(name: &str) -> Option<(Motion, f64)> {
    let mut text: String = name
        .to_lowercase()
        .chars()
        .filter(|c| !c.is_whitespace() && !"()^*.".contains(*c))
        .collect();
    for (long, short) in [
        ("meters", "m"),
        ("metres", "m"),
        ("meter", "m"),
        ("metre", "m"),
        ("seconds", "s"),
        ("second", "s"),
        ("sec", "s"),
        ("nano", "n"),
        ("micro", "u"),
        ("\u{b5}", "u"),
        ("\u{3bc}", "u"),
        ("milli", "m"),
        ("centi", "c"),
        ("kilo", "k"),
        ("\u{b2}", "2"),
        ("\u{207b}", "-"),
        ("\u{b9}", "1"),
    ] {
        text = text.replace(long, short);
    }
    let (per_metre, rest) = [
        ("nm", 1e9),
        ("um", 1e6),
        ("mm", 1e3),
        ("cm", 1e2),
        ("km", 1e-3),
        ("m", 1.0),
    ]
    .into_iter()
    .find_map(|(unit, n)| text.strip_prefix(unit).map(|rest| (n, rest)))?;
    let motion = match rest {
        "" => Motion::Displacement,
        "/s" | "s-1" => Motion::Velocity,
        "/s2" | "/s/s" | "s-2" => Motion::Acceleration,
        _ => return None,
    };
    Some((motion, per_metre))
}

impl Unit {
    /// The unit named `name`, in any case; [`UnitKind::Unknown`] for `None`
    /// and unknown names. ObsPy's table, and lengths in any spelling
    /// ([`length`]): ObsPy leaves some of its own unscaled
    /// (``NM/(S**2)``) and does not know others (``um/s``).
    #[must_use]
    pub fn parse(name: Option<&str>) -> Self {
        let Some(name) = name else {
            return Self::default();
        };
        if let Some((motion, scale)) = length(name) {
            return Self {
                kind: UnitKind::Motion(motion),
                scale,
                ground: true,
            };
        }
        let kind = match name.to_uppercase().as_str() {
            "M/M" | "M**3/M**3" => UnitKind::Motion(Motion::Displacement),
            "COUNT" | "COUNTS" => UnitKind::Counts,
            "V" | "VOLT" | "VOLTS" | "V/M" | "T" | "PA" | "PASCAL" | "PASCALS" | "MBAR" => {
                UnitKind::Other
            }
            _ => UnitKind::Unknown,
        };
        Self {
            kind,
            ..Self::default()
        }
    }

    /// The motion of a kinematic unit.
    #[must_use]
    pub fn motion(self) -> Option<Motion> {
        match self.kind {
            UnitKind::Motion(m) => Some(m),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table() {
        let v = Unit::parse(Some("m/s"));
        assert_eq!(v.motion(), Some(Motion::Velocity));
        assert_eq!(v.scale, 1.0);
        assert_eq!(Unit::parse(Some("CM/S")).scale, 1e2);
        assert_eq!(Unit::parse(Some("mm")).scale, 1e3);
        assert_eq!(Unit::parse(Some("NM/S**2")).scale, 1e9);
        assert_eq!(
            Unit::parse(Some("M/M")).motion(),
            Some(Motion::Displacement)
        );
        assert_eq!(Unit::parse(Some("Pa")).kind, UnitKind::Other);
        assert_eq!(Unit::parse(Some("counts")).kind, UnitKind::Counts);
        assert_eq!(Unit::parse(Some("furlong")).kind, UnitKind::Unknown);
        assert_eq!(Unit::parse(None), Unit::default());
        assert_eq!(Unit::parse(Some("V")).motion(), None);
        assert_eq!(Motion::Displacement.order(), 0);
        assert_eq!(Motion::Velocity.order(), 1);
        assert_eq!(Motion::Acceleration.order(), 2);
    }

    #[test]
    fn lengths() {
        use Motion::{Acceleration, Displacement, Velocity};
        for (names, motion, scale) in [
            ("M|m|Meters|METRE", Displacement, 1.0),
            ("NM|nanometers", Displacement, 1e9),
            (
                "M/S|M/SEC|m s^-1|m*s**-1|meters/second|m.s-1|M/(S)|m s\u{207b}\u{b9}",
                Velocity,
                1.0,
            ),
            ("NM/S|nm s^-1|nm/sec", Velocity, 1e9),
            (
                "UM/S|\u{b5}m/s|\u{3bc}m/s|micrometers/second",
                Velocity,
                1e6,
            ),
            ("KM/S", Velocity, 1e-3),
            (
                "M/S**2|M/(S**2)|M/SEC**2|M/(SEC**2)|M/S/S|m/s^2|m/s\u{b2}|m s^-2|meters/second/second",
                Acceleration,
                1.0,
            ),
            (
                "CM/S**2|CM/(S**2)|CM/SEC**2|CM/(SEC**2)|cm/s/s",
                Acceleration,
                1e2,
            ),
            ("MM/S**2|MM/(S**2)|MM/SEC**2|MM/(SEC**2)", Acceleration, 1e3),
            ("NM/S**2|NM/(S**2)|NM/SEC**2|NM/(SEC**2)", Acceleration, 1e9),
        ] {
            for name in names.split('|') {
                let u = Unit::parse(Some(name));
                assert_eq!((u.motion(), u.scale), (Some(motion), scale), "{name}");
                assert!(u.ground, "{name}");
            }
        }
        // Strain counts as displacement; the rest is no motion.
        assert!(!Unit::parse(Some("M/M")).ground);
        assert!(!Unit::parse(Some("M**3/M**3")).ground);
        for name in [
            "", "C", "c", "AU", "PC", "LY", "A0", "CH", "LI", "PX", "C/S", "PA", "MBAR", "V",
            "COUNTS", "M2", "M**2", "M/S**3", "1/M", "MIN", "MS", "furlong",
        ] {
            let u = Unit::parse(Some(name));
            assert_eq!(
                (u.motion(), u.scale, u.ground),
                (None, 1.0, false),
                "{name}"
            );
        }
    }
}
