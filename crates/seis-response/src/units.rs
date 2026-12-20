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
    /// A known non-kinematic unit: volts, counts, tesla or pressure.
    Other,
    /// A unit ObsPy does not know (or none).
    Unknown,
}

/// A parsed unit: its kind and the factor to SI (``CM/S``: 100).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Unit {
    /// Displacement, velocity, acceleration or another kind.
    pub kind: UnitKind,
    /// ObsPy's scale factor for the unit (1e2 for cm, 1e3 for mm, 1e9 for
    /// nm, else 1).
    pub scale: f64,
    /// Whether `scale` takes it to m, m/s or m/s² of ground motion: not
    /// for strain, nor for the spellings ObsPy leaves unscaled
    /// (``NM/(S**2)``).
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

impl Unit {
    /// The unit named `name` (case-insensitive), with ObsPy's table;
    /// [`UnitKind::Unknown`] for `None` and unknown names.
    #[must_use]
    pub fn parse(name: Option<&str>) -> Self {
        let Some(name) = name else {
            return Self::default();
        };
        let key = name.to_uppercase();
        let kind = match key.as_str() {
            "M" | "NM" | "CM" | "MM" | "M/M" | "M**3/M**3" => {
                UnitKind::Motion(Motion::Displacement)
            }
            "M/S" | "M/SEC" | "NM/S" | "NM/SEC" | "CM/S" | "CM/SEC" | "MM/S" | "MM/SEC" => {
                UnitKind::Motion(Motion::Velocity)
            }
            "M/S**2" | "M/(S**2)" | "M/SEC**2" | "M/(SEC**2)" | "M/S/S" | "NM/S**2"
            | "NM/(S**2)" | "NM/SEC**2" | "NM/(SEC**2)" | "CM/S**2" | "CM/(S**2)" | "CM/SEC**2"
            | "CM/(SEC**2)" | "MM/S**2" | "MM/(S**2)" | "MM/SEC**2" | "MM/(SEC**2)" => {
                UnitKind::Motion(Motion::Acceleration)
            }
            "V" | "VOLT" | "VOLTS" | "V/M" | "COUNT" | "COUNTS" | "T" | "PA" | "PASCAL"
            | "PASCALS" | "MBAR" => UnitKind::Other,
            _ => UnitKind::Unknown,
        };
        // ObsPy's scale factors (only these spellings are scaled).
        let scale = match key.as_str() {
            "CM/S**2" | "CM/S" | "CM/SEC" | "CM" => 1e2,
            "MM/S**2" | "MM/S" | "MM/SEC" | "MM" => 1e3,
            "NM/S**2" | "NM/S" | "NM/SEC" | "NM" => 1e9,
            _ => 1.0,
        };
        let metres = matches!(
            key.as_str(),
            "M" | "M/S" | "M/SEC" | "M/S**2" | "M/(S**2)" | "M/SEC**2" | "M/(SEC**2)" | "M/S/S"
        );
        Self {
            kind,
            scale,
            ground: metres || scale != 1.0,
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
        // Spelled differently: same kind, no scale (as ObsPy).
        let u = Unit::parse(Some("NM/(S**2)"));
        assert_eq!((u.motion(), u.scale), (Some(Motion::Acceleration), 1.0));
        assert_eq!(
            Unit::parse(Some("M/M")).motion(),
            Some(Motion::Displacement)
        );
        assert_eq!(Unit::parse(Some("Pa")).kind, UnitKind::Other);
        assert_eq!(Unit::parse(Some("counts")).kind, UnitKind::Other);
        assert_eq!(Unit::parse(Some("furlong")).kind, UnitKind::Unknown);
        assert_eq!(Unit::parse(None), Unit::default());
        assert_eq!(Unit::parse(Some("V")).motion(), None);
        for (name, ground) in [
            ("m/s", true),
            ("M/(S**2)", true),
            ("nm/s**2", true),
            ("NM/(S**2)", false),
            ("CM/SEC**2", false),
            ("M/M", false),
            ("M**3/M**3", false),
            ("PA", false),
            ("furlong", false),
        ] {
            assert_eq!(Unit::parse(Some(name)).ground, ground, "{name}");
        }
        assert_eq!(Motion::Displacement.order(), 0);
        assert_eq!(Motion::Velocity.order(), 1);
        assert_eq!(Motion::Acceleration.order(), 2);
    }
}
