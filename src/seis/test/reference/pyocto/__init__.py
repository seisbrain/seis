"""
PyOcto 0.2.2 (Münchmeyer, 2024; MIT), the original that
`seis.associate.octo` is tested against: the PyPI package ``pyocto==0.2.2``,
imported in process. It is not a dependency of seis and is not vendored;
install it into the test environment (``pip install pyocto==0.2.2``, which
compiles its C++ core, or ``SEIS_PYOCTO=1 scripts/build_reference.sh``).
Its ``VelocityModel1D.create_model`` also needs pyrocko.
"""

from seis.test.reference.pyocto.core import VERSION, associate, available, load

__all__ = ["VERSION", "associate", "available", "load"]
