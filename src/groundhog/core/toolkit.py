"""The toolkit: a plain container of capabilities. Each consumer decides what it sees."""

from __future__ import annotations

import warnings
from types import SimpleNamespace
from typing import Any


class Toolkit(SimpleNamespace):
    def __setattr__(self, name: str, value: Any) -> None:
        if not name.startswith("_") and name in self.__dict__ and self.__dict__[name] is not value:
            warnings.warn(f"toolkit: overriding {name!r}", stacklevel=2)
        super().__setattr__(name, value)

    def has(self, *names: str) -> bool:
        return all(getattr(self, n, None) is not None for n in names)
