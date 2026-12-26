//! Keyword settings of the program bindings: one list per configuration
//! struct ([`settings!`]) gives both the keyword parser ([`apply`]) and the
//! dump of the values by their Python names ([`Settings::dump`], which
//! makes ``DEFAULTS``).
//!
//! A binding takes its settings as ``**params`` after its arrays, applies
//! them to the Rust defaults with [`apply`] (``None`` values are skipped,
//! as a keyword left ``None`` means the default), and exposes
//! ``check_params(**params)``, which applies them and runs the crate's
//! validation, so the Python layer can refuse bad parameters before it
//! reads any data. Unknown names raise ``TypeError`` (as Python does for a
//! function's keywords), values of the wrong kind ``ValueError("<name>:
//! ...")``.
//!
//! Value kinds convert through [`Setting`]: numbers, flags, counts
//! (``usize``, refusing negative values with [`super::count`]'s message),
//! seeds (``u64``, the same message), text, number sequences and tuples
//! are here; program-specific kinds (enums by name or code, tuples that
//! fill a struct) implement [`Setting`] in the program's binding, directly
//! or on a wrapper type named with ``as`` in the list.

use pyo3::BoundObject;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PyString, PyTuple};

use super::{count, value_error};

/// A value kind of a setting: read from Python (with `name` in the error)
/// and written back for ``DEFAULTS`` and resolved settings.
pub(crate) trait Setting: Sized {
    /// The value of `value` (never ``None``) for the setting `name`;
    /// ``ValueError("<name>: ...")`` if it has the wrong kind.
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self>;
    /// The value as Python sees it.
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>>;
}

/// ``ValueError("<name>: expected <what>, got <type>")``.
pub(crate) fn expected(name: &str, what: &str, value: &Bound<'_, PyAny>) -> PyErr {
    let kind = value
        .get_type()
        .name()
        .map_or_else(|_| "?".to_string(), |n| n.to_string());
    value_error(format!("{name}: expected {what}, got {kind}"))
}

/// Any value pyo3 converts both ways, with ``ValueError`` naming `what`.
fn convert<'py, T: FromPyObjectOwned<'py>>(
    value: &Bound<'py, PyAny>,
    name: &str,
    what: &str,
) -> PyResult<T> {
    value
        .extract::<T>()
        .map_err(|_| expected(name, what, value))
}

fn object<'py, T>(v: T, py: Python<'py>) -> PyResult<Bound<'py, PyAny>>
where
    T: IntoPyObject<'py>,
{
    v.into_pyobject(py)
        .map(BoundObject::into_any)
        .map(BoundObject::into_bound)
        .map_err(Into::into)
}

impl Setting for f64 {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        convert(value, name, "a number")
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        object(*self, py)
    }
}

impl Setting for bool {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        convert(value, name, "a bool")
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        object(*self, py)
    }
}

/// An integer (``bool`` refused, though Python counts it as one).
impl Setting for i64 {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        if value.is_instance_of::<PyBool>() {
            return Err(expected(name, "an integer", value));
        }
        convert(value, name, "an integer")
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        object(*self, py)
    }
}

/// A count: a non-negative integer ([`super::count`]).
impl Setting for usize {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        count(name, i64::get(value, name)?)
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        object(*self, py)
    }
}

/// A seed: a non-negative integer (the message of [`super::count`]).
impl Setting for u64 {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        count(name, i64::get(value, name)?)
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        object(*self, py)
    }
}

/// A count of at most ``u32::MAX``.
impl Setting for u32 {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        let n = usize::get(value, name)?;
        u32::try_from(n)
            .map_err(|_| value_error(format!("{name}: must be at most {}, got {n}", u32::MAX)))
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        object(*self, py)
    }
}

impl Setting for String {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        let s = value
            .cast::<PyString>()
            .map_err(|_| expected(name, "a str", value))?;
        Ok(s.to_str()?.to_owned())
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        object(self.as_str(), py)
    }
}

/// A sequence of numbers (a list or tuple, not a ``str``), put as a list.
impl Setting for Vec<f64> {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        convert(value, name, "a sequence of numbers")
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(PyList::new(py, self)?.into_any())
    }
}

/// `N` numbers, put as a list.
impl<const N: usize> Setting for [f64; N] {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        convert(value, name, &format!("a sequence of {N} numbers"))
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(PyList::new(py, self)?.into_any())
    }
}

/// An optional value: ``None`` is put for `None` (a given value is never
/// ``None``, which [`apply`] skips).
impl<T: Setting> Setting for Option<T> {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        T::get(value, name).map(Some)
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self {
            Some(v) => v.put(py),
            None => Ok(py.None().into_bound(py)),
        }
    }
}

/// The items of a tuple of `n` values.
fn items<'py>(value: &Bound<'py, PyAny>, name: &str, n: usize) -> PyResult<Bound<'py, PyTuple>> {
    match value.cast::<PyTuple>() {
        Ok(t) if t.len() == n => Ok(t.clone()),
        _ => Err(expected(name, &format!("a tuple of {n} values"), value)),
    }
}

impl<A: Setting, B: Setting> Setting for (A, B) {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        let t = items(value, name, 2)?;
        Ok((
            A::get(&t.get_item(0)?, name)?,
            B::get(&t.get_item(1)?, name)?,
        ))
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(PyTuple::new(py, [self.0.put(py)?, self.1.put(py)?])?.into_any())
    }
}

impl<A: Setting, B: Setting, C: Setting, D: Setting> Setting for (A, B, C, D) {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        let t = items(value, name, 4)?;
        Ok((
            A::get(&t.get_item(0)?, name)?,
            B::get(&t.get_item(1)?, name)?,
            C::get(&t.get_item(2)?, name)?,
            D::get(&t.get_item(3)?, name)?,
        ))
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let v = [
            self.0.put(py)?,
            self.1.put(py)?,
            self.2.put(py)?,
            self.3.put(py)?,
        ];
        Ok(PyTuple::new(py, v)?.into_any())
    }
}

/// The option named by the string `value` among `options` (name, value),
/// for enum settings; ``ValueError`` listing the names otherwise.
pub(crate) fn choice<T: Copy>(
    value: &Bound<'_, PyAny>,
    name: &str,
    options: &[(&str, T)],
) -> PyResult<T> {
    let s = String::get(value, name)?;
    if let Some((_, v)) = options.iter().find(|(n, _)| *n == s) {
        return Ok(*v);
    }
    let names: Vec<String> = options.iter().map(|(n, _)| format!("'{n}'")).collect();
    let listed = match names.split_last() {
        Some((last, [])) => last.clone(),
        Some((last, rest)) => format!("{} or {last}", rest.join(", ")),
        None => String::new(),
    };
    Err(value_error(format!("{name}: must be {listed}, got {s:?}")))
}

/// The name of `value` among `options` (see [`choice`]).
pub(crate) fn choice_name<T: PartialEq>(value: &T, options: &[(&'static str, T)]) -> &'static str {
    let found = options.iter().find(|(_, v)| v == value);
    assert!(found.is_some(), "every value of an enum setting has a name");
    found.map_or("", |(n, _)| n)
}

/// A configuration struct whose fields are settings ([`settings!`]).
pub(crate) trait Settings {
    /// The Python names of the settings, in the order of the list.
    const NAMES: &'static [&'static str];
    /// Set the setting `name` from `value` (not ``None``); `Ok(false)` if
    /// there is no setting of that name.
    fn set(&mut self, name: &str, value: &Bound<'_, PyAny>) -> PyResult<bool>;
    /// Put every setting into `out` by its Python name, in list order.
    fn dump(&self, out: &Bound<'_, PyDict>) -> PyResult<()>;
}

/// ``TypeError`` for a keyword `name` that `function` does not take, as
/// Python words it.
pub(crate) fn unexpected_keyword(function: &str, name: &str) -> PyErr {
    PyTypeError::new_err(format!(
        "{function}() got an unexpected keyword argument '{name}'"
    ))
}

/// Call `set` with each keyword of `params`, in the given order; `set`
/// returns false for a name it does not know, and `unknown` makes the
/// error for it. `set` gets ``None`` values too: [`skip_none`] wraps a
/// setter that ignores them.
pub(crate) fn apply_with(
    params: Option<&Bound<'_, PyDict>>,
    mut set: impl FnMut(&str, &Bound<'_, PyAny>) -> PyResult<bool>,
    unknown: impl Fn(&str) -> PyErr,
) -> PyResult<()> {
    let Some(params) = params else {
        return Ok(());
    };
    for (key, value) in params.iter() {
        let key = key
            .cast::<PyString>()
            .map_err(|_| PyTypeError::new_err("keywords: must be strings"))?;
        let name = key.to_str()?;
        if !set(name, &value)? {
            return Err(unknown(name));
        }
    }
    Ok(())
}

/// A setter for [`apply_with`] that skips ``None`` values of the names
/// `known` accepts and passes the other values to `set`.
pub(crate) fn skip_none<'a>(
    known: impl Fn(&str) -> bool + 'a,
    mut set: impl FnMut(&str, &Bound<'_, PyAny>) -> PyResult<bool> + 'a,
) -> impl FnMut(&str, &Bound<'_, PyAny>) -> PyResult<bool> + 'a {
    move |n, v| if v.is_none() { Ok(known(n)) } else { set(n, v) }
}

/// [`apply_with`] for one configuration: unknown names raise
/// [`unexpected_keyword`] of `function`.
pub(crate) fn apply<S: Settings>(
    cfg: &mut S,
    params: Option<&Bound<'_, PyDict>>,
    function: &str,
) -> PyResult<()> {
    apply_with(
        params,
        // A None value is skipped, but only for a name the settings have.
        |n, v| {
            if v.is_none() {
                Ok(S::NAMES.contains(&n))
            } else {
                cfg.set(n, v)
            }
        },
        |n| unexpected_keyword(function, n),
    )
}

/// A new dict of the settings of `cfg` ([`Settings::dump`]).
pub(crate) fn dump<'py, S: Settings>(py: Python<'py>, cfg: &S) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    cfg.dump(&out)?;
    Ok(out)
}

/// Implement [`Settings`] for a configuration struct from one list of its
/// settings:
///
/// ```ignore
/// settings! { HashParams {
///     min_observations,                    // Python name == field, kind from the field type
///     "max_distance" => max_dist,          // renamed
///     "dxfix" => damping.dxfix,            // nested field
///     "trial_depth" => depth as Metres,    // converted through a wrapper type
/// } }
/// ```
///
/// A field's type implements [`Setting`]; with ``as W`` the wrapper `W`
/// does instead, with ``From`` conversions both ways to the field's type.
macro_rules! settings {
    (@name $name:literal; $($path:ident).+) => { $name };
    (@name ; $field:ident) => { stringify!($field) };
    (@get $value:expr, $name:expr) => {
        $crate::common::settings::Setting::get($value, $name)?
    };
    (@get $value:expr, $name:expr, $wrap:ty) => {
        <$wrap as $crate::common::settings::Setting>::get($value, $name)?.into()
    };
    (@put $field:expr, $py:expr) => {
        $crate::common::settings::Setting::put(&$field, $py)?
    };
    (@put $field:expr, $py:expr, $wrap:ty) => {
        $crate::common::settings::Setting::put(&<$wrap>::from($field.clone()), $py)?
    };
    ($target:ty {
        $( $($name:literal =>)? $($path:ident).+ $(as $wrap:ty)? ),* $(,)?
    }) => {
        impl $crate::common::settings::Settings for $target {
            const NAMES: &'static [&'static str] = &[
                $( $crate::common::settings!(@name $($name)?; $($path).+) ),*
            ];

            fn set(
                &mut self,
                name: &str,
                value: &pyo3::Bound<'_, pyo3::PyAny>,
            ) -> pyo3::PyResult<bool> {
                $(
                    let key = $crate::common::settings!(@name $($name)?; $($path).+);
                    if name == key {
                        self.$($path).+ = $crate::common::settings!(@get value, key $(, $wrap)?);
                        return Ok(true);
                    }
                )*
                Ok(false)
            }

            fn dump(&self, out: &pyo3::Bound<'_, pyo3::types::PyDict>) -> pyo3::PyResult<()> {
                use pyo3::types::PyDictMethods;
                let py = out.py();
                $(
                    out.set_item(
                        $crate::common::settings!(@name $($name)?; $($path).+),
                        $crate::common::settings!(@put self.$($path).+, py $(, $wrap)?),
                    )?;
                )*
                Ok(())
            }
        }
    };
}
pub(crate) use settings;

/// An enum setting by name: `$wrap` wraps `$ty` with the `(name, value)`
/// options `$options`.
macro_rules! named {
    ($wrap:ident, $ty:ty, $options:expr) => {
        #[derive(Clone)]
        struct $wrap($ty);
        impl From<$ty> for $wrap {
            fn from(v: $ty) -> Self {
                Self(v)
            }
        }
        impl From<$wrap> for $ty {
            fn from(v: $wrap) -> Self {
                v.0
            }
        }
        impl $crate::common::settings::Setting for $wrap {
            fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
                $crate::common::settings::choice(value, name, $options).map(Self)
            }
            fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
                $crate::common::settings::choice_name(&self.0, $options)
                    .to_string()
                    .put(py)
            }
        }
    };
}
pub(crate) use named;
