//! ``seis._seis.common.Projection``: the shared map projection
//! (``seis_core::proj``).

use numpy::{IntoPyArray, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use rayon::prelude::*;
use seis_core::proj::{Ellipsoid, Projection, ProjectionKind};

use super::units::{km, m};
use super::{Addresses, MAX_ROWS, detach, limit, rows_checked, value_error};

/// A map projection between latitude and longitude (degrees) and a
/// rectangular frame in metres: x east, y north, after a clockwise rotation
/// of the axes. Build it with :meth:`from_trans` (NonLinLoc ``TRANS`` arguments
/// or a ``TRANSFORM`` line, NonLinLoc ellipsoid names), :meth:`from_proj`
/// (GrowClust3D's PROJ names) or :meth:`from_string` (the lossless text form
/// of :meth:`to_string`). Projections are immutable, hashable and compare
/// equal when every defining parameter is equal (the ellipsoid's table
/// included).
#[pyclass(frozen, eq, hash, module = "seis._seis.common", name = "Projection")]
#[derive(Clone, PartialEq, Hash)]
pub(crate) struct PyProjection {
    pub(crate) inner: Projection,
}

/// A float64 numpy array, or a copy of any array-like as one.
fn float_array<'py>(
    np: &Bound<'py, PyModule>,
    v: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    np.call_method1("asarray", (v, np.getattr("float64")?))
        .map_err(|e| PyValueError::new_err(format!("{name}: must be numbers: {e}")))
}

/// The coordinates `a` and `b` as two 1-D float64 arrays of one length,
/// and the shape to give the results (None: 1-D). Two 1-D float64 arrays
/// are borrowed as they are; other inputs are converted and broadcast with
/// numpy (a scalar is read in place with a zero stride; a partial broadcast
/// of arrays is copied, at most [`MAX_ROWS`] values).
#[allow(clippy::type_complexity)]
fn flat_pair<'py>(
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    names: [&str; 2],
) -> PyResult<(
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, f64>,
    Option<Bound<'py, PyTuple>>,
)> {
    if let (Ok(x), Ok(y)) = (
        a.extract::<PyReadonlyArray1<'py, f64>>(),
        b.extract::<PyReadonlyArray1<'py, f64>>(),
    ) {
        return Ok((x, y, None));
    }
    let py = a.py();
    let np = py.import("numpy")?;
    let (a, b) = (
        float_array(&np, a, names[0])?,
        float_array(&np, b, names[1])?,
    );
    let shape = np
        .call_method1(
            "broadcast_shapes",
            (a.getattr("shape")?, b.getattr("shape")?),
        )
        .map_err(|_| {
            PyValueError::new_err(format!(
                "{} and {} have different shapes",
                names[0], names[1]
            ))
        })?
        .cast_into::<PyTuple>()
        .map_err(PyErr::from)?;
    let dims: Vec<usize> = shape.extract()?;
    let n = dims
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| PyValueError::new_err("too many points"))?;
    let flat = |v: Bound<'py, PyAny>| -> PyResult<PyReadonlyArray1<'py, f64>> {
        let vs: Vec<usize> = v.getattr("shape")?.extract()?;
        let size: usize = v.getattr("size")?.extract()?;
        let out = if vs == dims {
            v.call_method1("reshape", (-1,))?
        } else if size == 1 {
            np.call_method1("broadcast_to", (v.call_method1("reshape", (-1,))?, (n,)))?
        } else {
            limit("the number of broadcast points", n, MAX_ROWS)?;
            np.call_method1("broadcast_to", (v, &shape))?
                .call_method1("reshape", (-1,))?
        };
        out.extract()
    };
    let (x, y) = (flat(a)?, flat(b)?);
    Ok((x, y, Some(shape)))
}

impl PyProjection {
    /// `f` of the pairs of coordinates `a` and `b` on seis's pool, as two
    /// arrays of the inputs' broadcast shape (plus the input addresses
    /// with `debug`).
    fn map<'py>(
        &self,
        py: Python<'py>,
        a: &Bound<'py, PyAny>,
        b: &Bound<'py, PyAny>,
        names: [&str; 2],
        debug: bool,
        f: impl Fn(&Projection, f64, f64) -> (f64, f64) + Sync,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let (a, b, shape) = flat_pair(a, b, names)?;
        let mut addresses = Addresses::new(debug);
        let (u, v) = (addresses.view(&a, names[0])?, addresses.view(&b, names[1])?);
        rows_checked(&[(names[0], &u), (names[1], &v)], MAX_ROWS)?;
        let p = &self.inner;
        let (x, y): (Vec<f64>, Vec<f64>) = detach(py, || {
            (0..u.len())
                .into_par_iter()
                .map(|i| f(p, u[i], v[i]))
                .unzip()
        })?;
        let (x, y) = (x.into_pyarray(py).into_any(), y.into_pyarray(py).into_any());
        let (x, y) = match shape {
            Some(s) => (
                x.call_method1("reshape", (&s,))?,
                y.call_method1("reshape", (&s,))?,
            ),
            None => (x, y),
        };
        if debug {
            let d = PyDict::new(py);
            addresses.attach(&d)?;
            let d = d.get_item("_input_addresses")?.expect("attached");
            PyTuple::new(py, [x, y, d])
        } else {
            PyTuple::new(py, [x, y])
        }
    }
}

#[pymethods]
impl PyProjection {
    /// The projection of NonLinLoc ``TRANS`` arguments (``"NONE"``,
    /// ``"SIMPLE lat0 lon0 rot"``, ``"SDC ..."``,
    /// ``"AZIMUTHAL_EQUIDIST WGS-84 lat0 lon0 rot"``,
    /// ``"LAMBERT ellipsoid lat0 lon0 parallel1 parallel2 rot"``,
    /// ``"TRANS_MERC ellipsoid lat0 lon0 rot [UseFalseEasting [FalseEasting
    /// [ScaleFactor]]]"``) or of a ``TRANSFORM`` line of a grid header or hyp
    /// file, or a whole ``TRANS`` statement of a control file. Ellipsoid
    /// names are NonLinLoc's (``WGS-84``, ``Clarke-1880``, ...), with
    /// NonLinLoc's values; ranges are NonLinLoc's.
    #[staticmethod]
    fn from_trans(text: &str) -> PyResult<Self> {
        let text = match text.trim_start().split_once(char::is_whitespace) {
            Some(("TRANS", rest)) => rest,
            _ => text,
        };
        let inner = if text.trim_start().starts_with("TRANSFORM") {
            Projection::from_nll_transform(text)
                .map_err(value_error)?
                .unwrap_or_else(Projection::identity)
        } else {
            Projection::from_nll_trans(text).map_err(value_error)?
        };
        Ok(Self { inner })
    }

    /// A projection from GrowClust3D's PROJ names: ``kind`` is ``"tmerc"``,
    /// ``"aeqd"``, ``"merc"`` or ``"lcc"`` (with ``parallels``, the two
    /// standard parallels), ``ellipsoid`` a PROJ name (``"WGS84"``,
    /// ``"GRS80"``, ``"clrk66"``, ``"intl"``, ``"sphere"``, ...), origin
    /// ``latitude`` and ``longitude`` and clockwise ``rotation`` (degrees).
    /// ``scale`` and ``false_easting`` (m, added before the rotation) are
    /// for ``tmerc``.
    #[staticmethod]
    #[pyo3(signature = (
        kind, ellipsoid, latitude, longitude, rotation=0.0, parallels=None, *, scale=1.0,
        false_easting=0.0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn from_proj(
        kind: &str,
        ellipsoid: &str,
        latitude: f64,
        longitude: f64,
        rotation: f64,
        parallels: Option<(f64, f64)>,
        scale: f64,
        false_easting: f64,
    ) -> PyResult<Self> {
        let mut p =
            Projection::from_proj_names(kind, ellipsoid, latitude, longitude, rotation, parallels)
                .map_err(value_error)?;
        if p.kind() == ProjectionKind::TransverseMercator {
            p = p
                .with_scale_and_false_easting(scale, km(false_easting))
                .map_err(value_error)?;
        } else if (scale, false_easting) != (1.0, 0.0) {
            return Err(PyValueError::new_err(
                "scale and false_easting need a transverse Mercator (tmerc) projection",
            ));
        }
        Ok(Self { inner: p })
    }

    /// The projection of its lossless text form (:meth:`to_string`).
    /// NonLinLoc ``TRANS`` text raises ``ValueError`` naming
    /// :meth:`from_trans`, which reads it.
    #[staticmethod]
    fn from_string(text: &str) -> PyResult<Self> {
        match Projection::from_string(text) {
            Ok(inner) => Ok(Self { inner }),
            Err(_) if Self::from_trans(text).is_ok() => Err(PyValueError::new_err(format!(
                "{text:?} is NonLinLoc TRANS text: read it with Projection.from_trans() \
                 (from_string reads the lossless form of to_string())"
            ))),
            Err(e) => Err(value_error(e)),
        }
    }

    /// The lossless text form: kind, ellipsoid (table and name, or radius
    /// and flattening), origin, rotation, parallels, scale and false easting,
    /// with every number in a form that reads back exactly.
    #[pyo3(name = "to_string")]
    fn text(&self) -> String {
        self.inner.to_string()
    }

    fn __repr__(&self) -> String {
        format!("Projection.from_string({:?})", self.inner.to_string())
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, (String,))> {
        let f = py.get_type::<Self>().getattr("from_string")?;
        Ok((f, (self.inner.to_string(),)))
    }

    /// Rectangular ``(x, y)`` (m) of ``latitude`` and ``longitude``
    /// (degrees): arrays or scalars of one shape or broadcastable, giving
    /// float64 arrays of that shape. Points outside the projection's domain
    /// give non-finite values. 1-D float64 arrays are read without a copy.
    #[pyo3(signature = (latitude, longitude, *, _debug_input_addresses=false))]
    fn to_xy<'py>(
        &self,
        py: Python<'py>,
        latitude: &Bound<'py, PyAny>,
        longitude: &Bound<'py, PyAny>,
        _debug_input_addresses: bool,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let names = ["latitude", "longitude"];
        self.map(
            py,
            latitude,
            longitude,
            names,
            _debug_input_addresses,
            |p, a, b| {
                let (x, y) = p.to_xy(a, b);
                (m(x), m(y))
            },
        )
    }

    /// ``(latitude, longitude)`` (degrees) of rectangular ``x`` and ``y``
    /// (m); the inverse of :meth:`to_xy`.
    #[pyo3(signature = (x, y, *, _debug_input_addresses=false))]
    fn to_latlon<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        y: &Bound<'py, PyAny>,
        _debug_input_addresses: bool,
    ) -> PyResult<Bound<'py, PyTuple>> {
        self.map(py, x, y, ["x", "y"], _debug_input_addresses, |p, a, b| {
            p.to_latlon(km(a), km(b))
        })
    }

    /// GrowClust3D's reading of this projection (``nllgrid.jl``,
    /// ``check_proj``): NonLinLoc ellipsoids become PROJ ones by its name map
    /// (``International`` becomes ``new_intl``) and the spherical
    /// ``AZIMUTHAL_EQUIDIST`` becomes PROJ's ``aeqd``. ``NONE``, ``SIMPLE``
    /// and ``SDC`` have no equivalent (``ValueError``).
    fn with_proj_ellipsoid(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.growclust3d().map_err(value_error)?,
        })
    }

    /// The kind: ``"identity"`` (NonLinLoc ``NONE``), ``"simple"``,
    /// ``"sdc"``, ``"aeqd_sphere"`` (NonLinLoc ``AZIMUTHAL_EQUIDIST``),
    /// ``"aeqd"``, ``"tmerc"``, ``"merc"`` or ``"lcc"``.
    #[getter]
    fn kind(&self) -> &'static str {
        self.inner.kind().name()
    }

    /// The ellipsoid's name in its table, or None.
    #[getter]
    fn ellipsoid(&self) -> Option<&'static str> {
        self.inner.ellipsoid().and_then(|e| e.name())
    }

    /// The table of the ellipsoid's name: ``"nonlinloc"``, ``"proj"``, or
    /// None (no ellipsoid, or one given by radius and flattening).
    #[getter]
    fn ellipsoid_table(&self) -> Option<&'static str> {
        self.inner.ellipsoid().and_then(|e| e.table())
    }

    /// Equatorial radius of the ellipsoid (m), or None.
    #[getter]
    fn a(&self) -> Option<f64> {
        self.inner.ellipsoid().map(|e: Ellipsoid| e.a)
    }

    /// Flattening of the ellipsoid, or None.
    #[getter]
    fn f(&self) -> Option<f64> {
        self.inner.ellipsoid().map(|e: Ellipsoid| e.f)
    }

    /// Origin latitude (degrees).
    #[getter]
    fn latitude(&self) -> f64 {
        self.inner.origin().0
    }

    /// Origin longitude (degrees).
    #[getter]
    fn longitude(&self) -> f64 {
        self.inner.origin().1
    }

    /// Clockwise rotation of the axes (degrees).
    #[getter]
    fn rotation(&self) -> f64 {
        self.inner.rotation()
    }

    /// The standard parallels of ``lcc``, or None.
    #[getter]
    fn parallels(&self) -> Option<(f64, f64)> {
        match self.inner.kind() {
            ProjectionKind::LambertConformalConic { lat1, lat2 } => Some((lat1, lat2)),
            _ => None,
        }
    }

    /// Scale factor on the central meridian (``tmerc``; else 1).
    #[getter]
    fn scale(&self) -> f64 {
        self.inner.scale_and_false_easting().0
    }

    /// False easting (m).
    #[getter]
    fn false_easting(&self) -> f64 {
        m(self.inner.scale_and_false_easting().1)
    }

    /// The NonLinLoc ``TRANS`` arguments, or None if NonLinLoc cannot
    /// express the projection.
    #[getter]
    fn trans(&self) -> Option<String> {
        self.inner.nll_trans_args()
    }

    /// The NonLinLoc ``TRANSFORM`` line of grid headers, or None if
    /// NonLinLoc cannot express the projection.
    #[getter]
    fn transform(&self) -> Option<String> {
        self.inner.nll_transform_line()
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyProjection>()?;
    Ok(())
}
