"""
Phase association: grouping picks into events.

- `seis.associate.octo` (``octo``): Octo, octree space-time association
  based on PyOcto.
- `seis.associate.real` (``real``): REAL, rapid earthquake association
  and location by grid search around each initiating P pick.

```python
import seis.associate.octo as octo
import seis.associate.real as real
```
"""

from seis import _lazy

# The program subpackages, imported on first access (``seis.associate.octo``).
__getattr__, __dir__ = _lazy.attributes(__name__, globals(), modules=("octo", "real"))
