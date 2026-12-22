//! Brent's root finder as SciPy's `brentq` computes it (Brent, 1973,
//! *Algorithms for Minimization Without Derivatives*, ch. 4), so that the
//! refined ray parameters of `seis-taup` agree with ObsPy's.

/// Relative tolerance SciPy uses by default: four machine epsilons.
pub const RTOL: f64 = 4.0 * f64::EPSILON;

/// A root of `f` between `xa` and `xb`, where `f` changes sign, to within
/// `xtol + RTOL * |x|`, after at most `maxiter` iterations (the last
/// estimate when it does not converge). `None` when `f(xa)` and `f(xb)`
/// have the same sign. Errors of `f` end the search.
pub fn brentq<E>(
    mut f: impl FnMut(f64) -> Result<f64, E>,
    xa: f64,
    xb: f64,
    xtol: f64,
    maxiter: usize,
) -> Result<Option<f64>, E> {
    let mut xpre = xa;
    let mut xcur = xb;
    let (mut xblk, mut fblk, mut spre, mut scur) = (0.0, 0.0, 0.0, 0.0);
    let mut fpre = f(xpre)?;
    let mut fcur = f(xcur)?;
    if fpre == 0.0 {
        return Ok(Some(xpre));
    }
    if fcur == 0.0 {
        return Ok(Some(xcur));
    }
    if fpre.is_sign_negative() == fcur.is_sign_negative() {
        return Ok(None);
    }
    for _ in 0..maxiter {
        if fpre != 0.0 && fcur != 0.0 && fpre.is_sign_negative() != fcur.is_sign_negative() {
            xblk = xpre;
            fblk = fpre;
            scur = xcur - xpre;
            spre = scur;
        }
        if fblk.abs() < fcur.abs() {
            xpre = xcur;
            xcur = xblk;
            xblk = xpre;
            fpre = fcur;
            fcur = fblk;
            fblk = fpre;
        }
        let delta = (xtol + RTOL * xcur.abs()) / 2.0;
        let sbis = (xblk - xcur) / 2.0;
        if fcur == 0.0 || sbis.abs() < delta {
            return Ok(Some(xcur));
        }
        if spre.abs() > delta && fcur.abs() < fpre.abs() {
            let stry = if xpre == xblk {
                // interpolate
                -fcur * (xcur - xpre) / (fcur - fpre)
            } else {
                // extrapolate
                let dpre = (fpre - fcur) / (xpre - xcur);
                let dblk = (fblk - fcur) / (xblk - xcur);
                -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            };
            let bound = 3.0 * sbis.abs() - delta;
            let lim = if spre.abs() < bound {
                spre.abs()
            } else {
                bound
            };
            if 2.0 * stry.abs() < lim {
                spre = scur;
                scur = stry;
            } else {
                spre = sbis;
                scur = sbis;
            }
        } else {
            spre = sbis;
            scur = sbis;
        }
        xpre = xcur;
        fpre = fcur;
        if scur.abs() > delta {
            xcur += scur;
        } else {
            xcur += if sbis > 0.0 { delta } else { -delta };
        }
        fcur = f(xcur)?;
    }
    Ok(Some(xcur))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root(f: impl Fn(f64) -> f64, a: f64, b: f64, xtol: f64, n: usize) -> Option<f64> {
        brentq::<()>(|x| Ok(f(x)), a, b, xtol, n).unwrap()
    }

    #[test]
    fn finds_roots() {
        let r = root(|x| x * x - 2.0, 0.0, 2.0, 1e-12, 100).unwrap();
        assert!((r - 2f64.sqrt()).abs() < 1e-11);
        let r = root(|x| x.cos() - x, 0.0, 1.0, 1e-14, 100).unwrap();
        assert!((r.cos() - r).abs() < 1e-13);
        assert_eq!(root(|x| x, 0.0, 1.0, 1e-3, 10), Some(0.0));
        assert_eq!(root(|x| x - 1.0, 0.0, 1.0, 1e-3, 10), Some(1.0));
        assert_eq!(root(|x| x * x + 1.0, -1.0, 1.0, 1e-3, 10), None);
        // no iterations: the second end
        assert_eq!(root(|x| x - 0.3, 0.0, 1.0, 1e-3, 0), Some(1.0));
    }

    #[test]
    fn errors_end_the_search() {
        // both ends are evaluated first, as SciPy does
        let r = brentq(
            |x: f64| if x > 0.5 && x < 1.0 { Err("no") } else { Ok(x) },
            0.0,
            1.0,
            1e-3,
            10,
        );
        assert_eq!(r, Ok(Some(0.0)));
        let r = brentq(
            |x: f64| if x > 0.9 { Err("no") } else { Ok(x) },
            0.0,
            1.0,
            1e-3,
            10,
        );
        assert_eq!(r, Err("no"));
        let r = brentq(
            |x: f64| if x == 1.0 { Err("no") } else { Ok(x - 0.5) },
            0.0,
            1.0,
            1e-3,
            10,
        );
        assert_eq!(r, Err("no"));
    }
}
