"""Search policies — implementations of ``base.Search``.

``RotationSearch`` is the default the optimizer installs: the weighted
schedule that ``SimpleOptimizer(strategies=[...])`` has always run. Every
other search is an alternative answer to "what next?" that plugs into the
same loop.
"""

from groundhog.searches.rotation import RotationSearch

__all__ = ["RotationSearch"]
