"""
Phase association: grouping picks into events.

- `seis.associate.octo` (``octo``): Octo, octree space-time association
  based on PyOcto.

```python
import seis.associate.octo as octo
```
"""

from seis import _lazy

# The program subpackages, imported on first access (``seis.associate.octo``).
__getattr__, __dir__ = _lazy.attributes(__name__, globals(), modules=("octo",))
