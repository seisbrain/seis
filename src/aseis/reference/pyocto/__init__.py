"""
PyOcto 0.2.2 (Münchmeyer, 2024; MIT), the original that
:mod:`aseis.pyocto` is tested against: the PyPI package ``pyocto==0.2.2``,
imported in process. It is not a dependency of aseis and is not vendored;
install it into the test environment (``pip install pyocto==0.2.2``, which
compiles its C++ core, or ``ASEIS_PYOCTO=1 scripts/build_reference.sh``).
Its ``VelocityModel1D.create_model`` also needs pyrocko.
"""

from aseis.reference.pyocto.core import VERSION, associate, available, load

__all__ = ["VERSION", "associate", "available", "load"]
