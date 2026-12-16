"""`python -m seis.test`: run the self-test; exit with 1 if a check failed."""

import sys

from seis.test._selftest import main

sys.exit(main())
