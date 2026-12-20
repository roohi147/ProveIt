**[PROVEN]** (high · `bug`) **ZeroDivisionError when count == 0**

Removed positive count check causes ZeroDivisionError when count == 0.
- Confirmed by: call_graph:1 caller(s), 1 test(s)
- Blast radius: 1 direct caller(s), 1 related test file(s)
- Classification: `PROVEN_REGRESSION` (3/3 runs)
- Note: Observed behavior changed between base and head: confirm whether intended.
- Repro: `pytest -q test_proveit_fp_001_proven.py`

<details>
<summary>Minimal failing proof test (`test_proveit_fp_001_proven.py`)</summary>

```python
import pytest
from calc import split_total


def test_reg():
    split_total(10.0, 0)
```

</details>

```suggestion
    if count <= 0:
        raise ValueError('count must be positive')
    return total / count
```
