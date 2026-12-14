"""
The originals of :mod:`aseis.pick`, called with aseis's parameter names:
ObsPy's ``obspy.signal.trigger`` (C and Python, LGPL-3.0) and FilterPicker
1.1.0 by M. Bagagli (NumPy, MIT; PyPI ``filterpicker==1.1.0``, not an
aseis dependency: :func:`have_filterpicker110` tells whether it is
installed). See :mod:`aseis.reference.pick.core`.
"""

from aseis.reference.pick.core import (
    ar_aic,
    baer,
    characteristic,
    filterpicker110,
    have_filterpicker110,
    trigger,
)

__all__ = [
    "ar_aic",
    "baer",
    "characteristic",
    "filterpicker110",
    "have_filterpicker110",
    "trigger",
]
