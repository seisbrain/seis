//! Assemble flat [`Stations`], [`Picks`] and [`Trials`] arrays from parsed
//! Hypoinverse files, matching phase lines to stations as `hyphs.for` does.

use super::archive::ArchiveEvent;
use super::files::{DelayRecord, StationRecord};
use super::fortran::pad_chars;
use crate::error::{HypoError, invalid};
use crate::input::{Picks, Stations, Trials};
use ndarray::aview1;
use std::collections::HashMap;

/// Number of letters compared when matching phase lines to stations (the
/// `LET` command).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Letters {
    /// Station letters, 0 to 5.
    pub station: i64,
    /// Network letters, 0 to 2.
    pub network: i64,
    /// Channel letters, 0 to 3.
    pub channel: i64,
    /// Location letters, 0 to 2.
    pub location: i64,
}

impl Letters {
    /// The letter counts as lengths, or an error if one is outside 0 to the
    /// width of its archive field.
    fn lengths(self) -> Result<[usize; 4], HypoError> {
        let mut out = [0; 4];
        for (k, (name, n, width)) in [
            ("station", self.station, 5),
            ("network", self.network, 2),
            ("channel", self.channel, 3),
            ("location", self.location, 2),
        ]
        .into_iter()
        .enumerate()
        {
            if !(0..=width).contains(&n) {
                return Err(invalid(format!(
                    "{name} letters must be between 0 and {width}, got {n}"
                )));
            }
            out[k] = n as usize;
        }
        Ok(out)
    }
}

impl Default for Letters {
    /// `LET 5 2 3 2`, used by the aseis wrapper and the test event.
    fn default() -> Self {
        Self {
            station: 5,
            network: 2,
            channel: 3,
            location: 2,
        }
    }
}

/// Where trial hypocenters come from (the second `H71` parameter).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrialSource {
    /// No trials.
    None,
    /// The terminator line (`H71 x 1`): trial origin time, epicenter, depth
    /// and fix code.
    Terminator,
    /// The summary header line (`H71 x 3`): trial origin time, epicenter and
    /// depth. As in the original, no fix codes are read in this mode.
    Header,
}

/// Owned flat arrays ready for [`crate::locate`], with the codes of the
/// [`crate::input`] views (phase 0 P, 1 S; fix 0-3).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Dataset {
    pub latitude: Vec<f64>,
    pub longitude: Vec<f64>,
    pub elevation: Vec<f64>,
    pub p_delay: Vec<f64>,
    pub weight: Vec<f64>,
    pub site: Vec<i64>,
    pub event_offsets: Vec<i64>,
    pub pick_station: Vec<i64>,
    pub pick_phase: Vec<i64>,
    pub pick_time: Vec<f64>,
    pub pick_weight_code: Vec<i64>,
    /// Index of each pick's phase line within its archive event.
    pub pick_line: Vec<i64>,
    pub trial_latitude: Vec<f64>,
    pub trial_longitude: Vec<f64>,
    pub trial_depth: Vec<f64>,
    pub trial_origin_time: Vec<f64>,
    pub trial_fix: Vec<i64>,
    /// Archive event and phase line index of each phase line dropped
    /// because its station is unknown or its time is more than 6 minutes
    /// from the event's.
    pub skipped_event: Vec<i64>,
    pub skipped_line: Vec<i64>,
}

impl Dataset {
    /// Station view.
    pub fn stations(&self) -> Stations<'_> {
        Stations {
            latitude: aview1(&self.latitude),
            longitude: aview1(&self.longitude),
            elevation: aview1(&self.elevation),
            p_delay: Some(aview1(&self.p_delay)),
            s_delay: None,
            weight: Some(aview1(&self.weight)),
            site: Some(aview1(&self.site)),
        }
    }

    /// Pick view.
    pub fn picks(&self) -> Picks<'_> {
        Picks {
            event_offsets: aview1(&self.event_offsets),
            station: aview1(&self.pick_station),
            phase: aview1(&self.pick_phase),
            time: aview1(&self.pick_time),
            weight_code: aview1(&self.pick_weight_code),
        }
    }

    /// Trial view.
    pub fn trials(&self) -> Trials<'_> {
        Trials {
            latitude: aview1(&self.trial_latitude),
            longitude: aview1(&self.trial_longitude),
            depth: aview1(&self.trial_depth),
            origin_time: aview1(&self.trial_origin_time),
            fix: aview1(&self.trial_fix),
        }
    }
}

/// Location codes `"  "` (empty) and `"--"` are equivalent.
fn location_alternative(loc: &str) -> &str {
    match loc {
        "" => "--",
        "--" => "",
        other => other,
    }
}

/// Station rows by their compared code letters; the first record wins.
struct StationIndex {
    rows: HashMap<(String, String, String, String), usize>,
    letters: [usize; 4],
}

impl StationIndex {
    fn new(stations: &[StationRecord], letters: [usize; 4]) -> Self {
        let mut rows = HashMap::new();
        for (j, s) in stations.iter().enumerate() {
            for loc in [s.location.as_str(), location_alternative(&s.location)] {
                rows.entry(Self::key(letters, &s.station, &s.network, &s.channel, loc))
                    .or_insert(j);
            }
        }
        Self { rows, letters }
    }

    fn key(
        l: [usize; 4],
        sta: &str,
        net: &str,
        cha: &str,
        loc: &str,
    ) -> (String, String, String, String) {
        (
            pad_chars(sta, l[0]),
            pad_chars(net, l[1]),
            pad_chars(cha, l[2]),
            pad_chars(loc, l[3]),
        )
    }

    fn find(&self, sta: &str, net: &str, cha: &str, loc: &str) -> Option<usize> {
        self.rows
            .get(&Self::key(self.letters, sta, net, cha, loc))
            .copied()
    }
}

/// Build flat arrays from a station list, P delays and archive events.
///
/// Every station record becomes a station row; delays apply to all
/// channels whose station and network codes match. Phase lines are matched
/// to the first station record with the same codes (compared over the
/// `letters` lengths, an error if outside the field widths). Trial values of 0 mean "not given", as in the
/// original files.
pub fn build_dataset(
    stations: &[StationRecord],
    delays: &[DelayRecord],
    events: &[ArchiveEvent],
    letters: Letters,
    trials: TrialSource,
) -> Result<Dataset, HypoError> {
    let [ls, ln, lc, ll] = letters.lengths()?;
    let mut d = Dataset::default();
    // Later delay lines override earlier ones, as in `hydel.for`.
    let delay_of: HashMap<(String, String), f64> = delays
        .iter()
        .map(|r| {
            (
                (pad_chars(&r.station, ls), pad_chars(&r.network, ln)),
                r.delay,
            )
        })
        .collect();
    let mut site_ids: HashMap<(&str, &str, &str), i64> = HashMap::new();
    for s in stations {
        d.latitude.push(s.latitude);
        d.longitude.push(s.longitude);
        d.elevation.push(s.elevation);
        d.weight.push(s.weight);
        let key = (pad_chars(&s.station, ls), pad_chars(&s.network, ln));
        d.p_delay.push(delay_of.get(&key).copied().unwrap_or(0.0));
        let n = site_ids.len() as i64;
        let site = *site_ids
            .entry((s.station.as_str(), s.network.as_str(), s.location.as_str()))
            .or_insert(n);
        d.site.push(site);
    }
    let index = StationIndex::new(stations, [ls, ln, lc, ll]);
    d.event_offsets.push(0);
    for (e, ev) in events.iter().enumerate() {
        let known: Vec<Option<usize>> = ev
            .phases
            .iter()
            .map(|ph| index.find(&ph.station, &ph.network, &ph.channel, &ph.location))
            .collect();
        // Phase times are checked against the header minute when the trial
        // comes from the header, else against the first usable line.
        let reference = match trials {
            TrialSource::Header => ev.header.minute,
            _ => ev
                .phases
                .iter()
                .zip(&known)
                .find(|(_, j)| j.is_some())
                .map_or(ev.header.minute, |(ph, _)| ph.minute),
        };
        for (k, (ph, j)) in ev.phases.iter().zip(&known).enumerate() {
            match j {
                Some(j) if (ph.minute - reference).abs() <= 360.0 => {
                    for (code, reading) in [(0, &ph.p), (1, &ph.s)] {
                        if let Some(r) = reading {
                            d.pick_station.push(*j as i64);
                            d.pick_phase.push(code);
                            d.pick_time.push(r.time);
                            d.pick_weight_code.push(r.weight_code);
                            d.pick_line.push(k as i64);
                        }
                    }
                }
                _ => {
                    d.skipped_event.push(e as i64);
                    d.skipped_line.push(k as i64);
                }
            }
        }
        d.event_offsets.push(d.pick_station.len() as i64);
        let given = |v: f64| if v == 0.0 { f64::NAN } else { v };
        let (mut lat, mut lon, mut depth, mut ot, mut fix) =
            (f64::NAN, f64::NAN, f64::NAN, f64::NAN, 0);
        match (trials, &ev.terminator) {
            (TrialSource::Header, _) => {
                let h = &ev.header;
                lat = given(h.latitude);
                lon = given(h.longitude);
                depth = given(h.depth);
                if h.seconds != 0.0 {
                    ot = h.minute + h.seconds;
                }
            }
            (TrialSource::Terminator, Some(t)) => {
                fix = match t.fix {
                    '-' => 1,
                    'X' => 2,
                    'O' => 3,
                    _ => 0,
                };
                // `hyphs.for`: fixing the hypocenter needs an epicenter,
                // fixing the origin time an origin time; a zero depth or
                // second of a fix that stands is 0.001.
                let has_epicenter = t.latitude != 0.0 && t.longitude != 0.0;
                let has_time = t.hour + t.minute != 0 || t.seconds != 0.0;
                let allfix = fix == 3 && has_time;
                let hypofix = fix >= 2 && has_epicenter && (fix == 2 || allfix);
                let mut tlat = t.latitude;
                if tlat.abs() < 0.4 && t.longitude == 0.0 {
                    tlat = 0.0;
                }
                lat = given(tlat);
                lon = given(t.longitude);
                depth = given(t.depth);
                if (hypofix || allfix) && depth.is_nan() {
                    depth = 0.001;
                }
                let seconds = if allfix && t.seconds == 0.0 {
                    0.001
                } else {
                    t.seconds
                };
                let day = (reference / 86_400.0).floor() * 86_400.0;
                if has_time {
                    ot = day + (t.hour * 3600 + t.minute * 60) as f64 + seconds;
                }
            }
            _ => {}
        }
        d.trial_latitude.push(lat);
        d.trial_longitude.push(lon);
        d.trial_depth.push(depth);
        d.trial_origin_time.push(ot);
        d.trial_fix.push(fix);
    }
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::{read_archive, read_delays};

    fn station(name: &str, loc: &str) -> StationRecord {
        StationRecord {
            station: name.into(),
            network: "XX".into(),
            component1: String::new(),
            channel: "HHZ".into(),
            location: loc.into(),
            latitude: 38.0,
            longitude: -122.0,
            elevation: 100.0,
            weight: 1.0,
        }
    }

    fn phase(name: &str, minute: &str, psec: &str, loc: &str) -> String {
        format!(
            "{:<111}{loc}",
            format!("{name:<5}XX  HHZ  P 0{minute}{psec:>5}")
        )
    }

    const HEADER: &str = "202006151200 51230 3000122 3000 1000";

    #[test]
    fn matching_trials_and_skips() {
        let stations = vec![
            station("AAA", ""),
            station("BBB", "01"),
            station("AAA", "--"),
            station("CCC", ""),
        ];
        let delays = read_delays("AAA   XX  0.10\nAAA   XX  0.20\n").unwrap();
        let term_x = format!("{:<62}{:>10}", "      1201 51230 30.0122 30.010.00X", 7);
        let term_o = format!("{:<62}{:>10}", "      0000     0 1500  0    0    0O", 8);
        let text = [
            HEADER.to_string(),
            phase("AAA", "202006151201", "1000", "--"),
            phase("BBB", "202006151201", "1100", "01"),
            phase("ZZZ", "202006151201", "1200", "--"),
            phase("CCC", "202006151210", "1300", "--"),
            term_x,
            HEADER.to_string(),
            phase("ZZZ", "202006151159", "1000", "--"),
            phase("CCC", "202006151202", "1000", "--"),
            term_o,
        ]
        .join("\n");
        let events = read_archive(&text).unwrap();
        let d = build_dataset(
            &stations,
            &delays,
            &events,
            Letters::default(),
            TrialSource::Terminator,
        )
        .unwrap();
        assert_eq!(d.p_delay, vec![0.2, 0.0, 0.2, 0.0]);
        assert_eq!(d.site, vec![0, 1, 2, 3]);
        assert_eq!(d.event_offsets, vec![0, 2, 3]);
        assert_eq!(d.pick_station, vec![0, 1, 3]);
        assert_eq!(d.skipped_event, vec![0, 0, 1]);
        assert_eq!(d.skipped_line, vec![2, 3, 0]);
        for bad in [
            Letters {
                station: 6,
                ..Letters::default()
            },
            Letters {
                network: -1,
                ..Letters::default()
            },
            Letters {
                channel: 4,
                ..Letters::default()
            },
            Letters {
                location: i64::MAX,
                ..Letters::default()
            },
        ] {
            let e = build_dataset(&stations, &delays, &events, bad, TrialSource::None);
            assert!(e.is_err(), "{bad:?}");
        }
        assert_eq!(d.pick_line, vec![0, 1, 1]);
        let minute = 1_592_222_460.0;
        assert!((d.pick_time[0] - (minute + 10.0)).abs() < 1e-9);
        // Event 1: X with a full trial.
        assert_eq!(d.trial_fix[0], 2);
        assert!((d.trial_latitude[0] - 30.5).abs() < 1e-12);
        assert!((d.trial_longitude[0] + 122.5).abs() < 1e-12);
        assert_eq!(d.trial_depth[0], 10.0);
        assert!((d.trial_origin_time[0] - (minute + 5.12)).abs() < 1e-9);
        // Event 2: O without a time or an epicenter: nothing is fixed, so
        // a blank depth stays "not given". A latitude below 0.4 degrees
        // without a longitude is not a trial (old instruction field).
        assert_eq!(d.trial_fix[1], 3);
        assert!(d.trial_origin_time[1].is_nan());
        assert!(d.trial_latitude[1].is_nan() && d.trial_longitude[1].is_nan());
        assert!(d.trial_depth[1].is_nan());
        let view = (d.stations(), d.picks(), d.trials());
        assert!(view.0.validate().is_ok());
        assert!(view.1.validate().is_ok());
        assert!(view.2.validate(2).is_ok());
    }

    /// The fix rules of `hyphs.for` for `O` and `X` terminators.
    #[test]
    fn fix_rules() {
        let stations = vec![station("AAA", "")];
        // (time, epicenter, fix) -> (trial depth, origin second).
        let epi = "30 3000122 3000";
        let cases = [
            // O with a time but no epicenter: only the origin time "fix"
            // stands, so a blank depth becomes 0.001.
            ("1201 512", "", 'O', 0.001, 5.12),
            // O with an epicenter but no time: only the depth is fixed
            // (`DEPFIX` stays set), at the configured trial depth.
            ("0000    ", epi, 'O', f64::NAN, f64::NAN),
            // O with a time on the minute: the second becomes 0.001.
            ("1201    ", epi, 'O', 0.001, 0.001),
            // X without an epicenter: nothing is fixed.
            ("1201 512", "", 'X', f64::NAN, 5.12),
            // X with an epicenter.
            ("1201 512", epi, 'X', 0.001, 5.12),
        ];
        for (k, (time, epi, fix, depth, second)) in cases.iter().enumerate() {
            let term = format!("      {time:8}{epi:15}{:5}{fix}", "");
            let text = [
                HEADER.to_string(),
                phase("AAA", "202006151201", "1000", ""),
                format!("{term:<62}{:>10}", 1),
            ]
            .join("\n");
            let events = read_archive(&text).unwrap();
            let d = build_dataset(
                &stations,
                &[],
                &events,
                Letters::default(),
                TrialSource::Terminator,
            )
            .unwrap();
            let z = d.trial_depth[0];
            assert!(z == *depth || (z.is_nan() && depth.is_nan()), "{k}: {z}");
            let ot = d.trial_origin_time[0] - 1_592_222_460.0;
            assert!(
                (ot - second).abs() < 1e-6 || (ot.is_nan() && second.is_nan()),
                "{k}: {ot}"
            );
        }
    }

    #[test]
    fn header_trials_and_letters() {
        let stations = vec![station("ABCDE", "")];
        let text = [
            HEADER.to_string(),
            phase("ABCDX", "202006151201", "1000", "  "),
            format!("{:<62}{:>10}", "", 1),
            "202006151200   0 0 0.00  0 0.00    0".to_string(),
            phase("ABCDE", "202006151201", "1000", ""),
        ]
        .join("\n");
        let events = read_archive(&text).unwrap();
        let letters = Letters {
            station: 4,
            ..Letters::default()
        };
        let d = build_dataset(&stations, &[], &events, letters, TrialSource::Header).unwrap();
        assert_eq!(d.pick_station, vec![0, 0]);
        assert!((d.trial_origin_time[0] - (1_592_222_400.0 + 5.12)).abs() < 1e-9);
        assert!((d.trial_latitude[0] - 30.5).abs() < 1e-12);
        assert_eq!(d.trial_depth[0], 10.0);
        assert_eq!(d.trial_fix[0], 0);
        // Zeros in the header are "not given".
        assert!(d.trial_origin_time[1].is_nan() && d.trial_latitude[1].is_nan());
        assert!(d.trial_depth[1].is_nan());
        let none = build_dataset(&stations, &[], &events, letters, TrialSource::None).unwrap();
        assert!(none.trial_latitude.iter().all(|x| x.is_nan()));
        assert_eq!(Letters::default().location, 2);
    }
}
