//! ``Trace.differentiate`` (``np.gradient``) and ``Trace.integrate``
//! (``scipy.integrate.cumulative_trapezoid`` with ``initial=0``), in place
//! and with numpy's and SciPy's operation order, so results are identical.

use crate::error::{Result, WaveformError};

/// Fails, as [`differentiate`] does, for fewer than two samples.
pub fn check_differentiate(npts: usize) -> Result<()> {
    if npts < 2 {
        return Err(WaveformError::invalid(
            "Shape of array too small to calculate a numerical gradient, at least \
             (edge_order + 1) elements are required.",
        ));
    }
    Ok(())
}

/// ``np.gradient(data, dx)``: central differences inside, one-sided first
/// differences at the ends.
pub fn differentiate(data: &mut [f64], dx: f64) -> Result<()> {
    check_differentiate(data.len())?;
    let n = data.len();
    let (first, last) = ((data[1] - data[0]) / dx, (data[n - 1] - data[n - 2]) / dx);
    let two_dx = 2.0 * dx;
    let mut prev = data[0];
    for i in 1..n - 1 {
        let cur = data[i];
        data[i] = (data[i + 1] - prev) / two_dx;
        prev = cur;
    }
    data[0] = first;
    data[n - 1] = last;
    Ok(())
}

/// ``cumulative_trapezoid(data, dx=dx, initial=0)``.
pub fn integrate(data: &mut [f64], dx: f64) {
    let Some(&first) = data.first() else {
        return;
    };
    let mut prev = first;
    data[0] = 0.0;
    // np.cumsum(d * (y[1:] + y[:-1]) / 2.0): the first sum is the first
    // term itself, then sequential accumulation.
    let mut acc: Option<f64> = None;
    for v in &mut data[1..] {
        let cur = *v;
        let term = dx * (cur + prev) / 2.0;
        let sum = acc.map_or(term, |a| a + term);
        acc = Some(sum);
        *v = sum;
        prev = cur;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradient() {
        let mut d = vec![1.0, 2.0, 4.0, 7.0, 11.0];
        differentiate(&mut d, 1.0).unwrap();
        assert_eq!(d, vec![1.0, 1.5, 2.5, 3.5, 4.0]);
        let mut d = vec![1.0, 3.0];
        differentiate(&mut d, 0.5).unwrap();
        assert_eq!(d, vec![4.0, 4.0]);
        assert!(differentiate(&mut [1.0], 1.0).is_err());
    }

    #[test]
    fn cumtrapz() {
        let mut d = vec![1.0, 2.0, 3.0, 4.0];
        integrate(&mut d, 2.0);
        assert_eq!(d, vec![0.0, 3.0, 8.0, 15.0]);
        let mut one = vec![5.0];
        integrate(&mut one, 1.0);
        assert_eq!(one, vec![0.0]);
        let mut empty: Vec<f64> = vec![];
        integrate(&mut empty, 1.0);
    }

    #[test]
    fn check_matches_differentiate() {
        assert!(check_differentiate(1).is_err());
        assert!(check_differentiate(2).is_ok());
    }
}
