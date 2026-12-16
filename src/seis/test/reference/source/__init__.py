"""
SourceSpec 1.8 (Satriano; CeCILL-2.1), the reference of `seis.source`'s
spectra and fits: the PyPI package ``sourcespec==1.8``, imported in
process. It is not a dependency of seis and is not vendored; install it
into the test environment (``pip install sourcespec==1.8 six``: SourceSpec
1.8 imports ``six`` without requiring it).
"""

from seis.test.reference.source.core import available, fit_records, modules

__all__ = ["available", "fit_records", "modules"]
