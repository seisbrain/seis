//! [`Table`]: named columns of a dict, borrowed without a copy.

use std::cell::{Cell, OnceCell, RefCell};

use numpy::ndarray::{ArrayView, ArrayView1, ArrayView2, Axis, Dimension};
use numpy::{Element, PyReadonlyArray, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::{Addresses, Strings, same_len, value_error, view};

/// Most columns one [`Table`] reads (the bindings read named columns, not
/// user-chosen ones, so this is never reached).
const MAX_COLUMNS: usize = 64;

/// A borrowed numpy column, held by a [`Table`] while its views live.
enum Held<'py> {
    F64(PyReadonlyArray1<'py, f64>),
    I64(PyReadonlyArray1<'py, i64>),
    Bool(PyReadonlyArray1<'py, bool>),
    F64x2(PyReadonlyArray2<'py, f64>),
}

/// The numpy arrays a [`Table`] reads, with how it names them in errors.
trait Column<'py>: Sized {
    /// "one-dimensional float64", ...
    const KIND: &'static str;
    fn hold(self) -> Held<'py>;
    fn held<'a>(h: &'a Held<'py>) -> Option<&'a Self>;
}

macro_rules! column {
    ($t:ty, $variant:ident, $kind:literal) => {
        impl<'py> Column<'py> for $t {
            const KIND: &'static str = $kind;
            fn hold(self) -> Held<'py> {
                Held::$variant(self)
            }
            fn held<'a>(h: &'a Held<'py>) -> Option<&'a Self> {
                match h {
                    Held::$variant(a) => Some(a),
                    _ => None,
                }
            }
        }
    };
}
column!(PyReadonlyArray1<'py, f64>, F64, "one-dimensional float64");
column!(PyReadonlyArray1<'py, i64>, I64, "one-dimensional int64");
column!(PyReadonlyArray1<'py, bool>, Bool, "one-dimensional bool");
column!(PyReadonlyArray2<'py, f64>, F64x2, "two-dimensional float64");

/// The columns of a table passed as a dict (``{"latitude": array, ...}``),
/// read by name: numeric columns as views of the numpy arrays (no copy,
/// checked as [`view`] checks them), text columns as [`Strings`] (Arrow
/// read in place). A column is required unless read with an ``_opt``
/// getter, which takes a missing column or ``None`` as absent. Errors name
/// a column as ``table['column']``: ``"<table> needs the column '<c>'"``
/// for a missing one (or [`Table::missing_message`]), ``"<table>['<c>'] must be a one-dimensional float64
/// array"`` for another dtype or dimension.
///
/// The table records the length of every column it read (for
/// [`Table::same_len`]) and its data address as ``table['column']`` (for
/// [`Table::record`] into the zero-copy proof's [`Addresses`]).
pub(crate) struct Table<'py> {
    name: &'static str,
    dict: Bound<'py, PyDict>,
    held: [OnceCell<Held<'py>>; MAX_COLUMNS],
    n_held: Cell<usize>,
    lens: RefCell<Vec<(String, usize)>>,
    addresses: RefCell<Vec<(String, usize)>>,
    missing: Option<fn(&str) -> String>,
}

impl<'py> Table<'py> {
    /// The columns of `dict`, called `name` in errors.
    pub(crate) fn new(name: &'static str, dict: &Bound<'py, PyDict>) -> Self {
        Self {
            name,
            dict: dict.clone(),
            held: [const { OnceCell::new() }; MAX_COLUMNS],
            n_held: Cell::new(0),
            lens: RefCell::new(Vec::new()),
            addresses: RefCell::new(Vec::new()),
            missing: None,
        }
    }

    /// The table with `message(column)` as the error of a missing column.
    pub(crate) fn missing_message(mut self, message: fn(&str) -> String) -> Self {
        self.missing = Some(message);
        self
    }

    /// How errors name `column`: ``table['column']``.
    pub(crate) fn label(&self, column: &str) -> String {
        format!("{}['{column}']", self.name)
    }

    /// The value of `column`, None if it is missing or ``None``.
    fn item_opt(&self, column: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
        Ok(self.dict.get_item(column)?.filter(|v| !v.is_none()))
    }

    /// The value of `column`, which must be given.
    fn item(&self, column: &str) -> PyResult<Bound<'py, PyAny>> {
        self.item_opt(column)?.ok_or_else(|| {
            value_error(match self.missing {
                Some(message) => message(column),
                None => format!("{} needs the column '{column}'", self.name),
            })
        })
    }

    /// `item`, the value of `column`, as a numpy array held while the
    /// table lives.
    fn array<T, D>(&self, column: &str, item: Bound<'py, PyAny>) -> PyResult<ArrayView<'_, T, D>>
    where
        T: Element + 'static,
        D: Dimension + 'static,
        PyReadonlyArray<'py, T, D>: Column<'py> + FromPyObjectOwned<'py>,
    {
        let label = self.label(column);
        let array: PyReadonlyArray<'py, T, D> = item.extract().map_err(|_| {
            value_error(format!(
                "{label}: must be a {} array",
                <PyReadonlyArray<'py, T, D>>::KIND
            ))
        })?;
        let k = self.n_held.get();
        assert!(
            k < MAX_COLUMNS,
            "a table reads at most {MAX_COLUMNS} columns"
        );
        self.n_held.set(k + 1);
        let held = self.held[k].get_or_init(|| array.hold());
        let array = <PyReadonlyArray<'py, T, D>>::held(held).expect("held as its own kind");
        let v = view(array, &label)?;
        self.lens
            .borrow_mut()
            .push((label.clone(), v.len_of(Axis(0))));
        self.addresses
            .borrow_mut()
            .push((label, v.as_ptr() as usize));
        Ok(v)
    }

    /// A float64 column.
    pub(crate) fn f64(&self, column: &str) -> PyResult<ArrayView1<'_, f64>> {
        self.array(column, self.item(column)?)
    }

    /// An optional float64 column.
    pub(crate) fn f64_opt(&self, column: &str) -> PyResult<Option<ArrayView1<'_, f64>>> {
        self.item_opt(column)?
            .map(|item| self.array(column, item))
            .transpose()
    }

    /// A two-dimensional float64 column (its rows are the table's rows).
    pub(crate) fn f64_2d(&self, column: &str) -> PyResult<ArrayView2<'_, f64>> {
        self.array(column, self.item(column)?)
    }

    /// An int64 column.
    pub(crate) fn i64(&self, column: &str) -> PyResult<ArrayView1<'_, i64>> {
        self.array(column, self.item(column)?)
    }

    /// A bool column.
    pub(crate) fn bool(&self, column: &str) -> PyResult<ArrayView1<'_, bool>> {
        self.array(column, self.item(column)?)
    }

    /// A text column without nulls ([`Strings::extract_valid`]: an Arrow
    /// string array or stream, read in place, or a sequence of ``str``),
    /// its Arrow buffer addresses recorded as ``table['column'][k].data``
    /// (see [`Addresses::strings`]).
    pub(crate) fn text(&self, column: &str) -> PyResult<Strings> {
        let item = self.item(column)?;
        let label = self.label(column);
        let s = Strings::extract_valid(&item, &label)?;
        self.lens.borrow_mut().push((label.clone(), s.len()));
        if let Strings::Arrow(a) = &s {
            self.addresses.borrow_mut().extend(
                a.addresses()
                    .into_iter()
                    .map(|(k, p)| (format!("{label}{k}"), p)),
            );
        }
        Ok(s)
    }

    /// The common length of the columns read so far, at most `max`
    /// ([`same_len`]: ``ValueError`` naming the first column of another
    /// length, or the limit); 0 if none was read.
    pub(crate) fn same_len(&self, max: usize) -> PyResult<usize> {
        let lens = self.lens.borrow();
        let lens: Vec<(&str, usize)> = lens.iter().map(|(n, l)| (n.as_str(), *l)).collect();
        same_len(&lens, max)
    }

    /// Record the data address of every column read, as ``table['column']``.
    pub(crate) fn record(&self, a: &mut Addresses) {
        for (name, address) in self.addresses.borrow().iter() {
            a.record(name, *address as *const u8);
        }
    }
}
