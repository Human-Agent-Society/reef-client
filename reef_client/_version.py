"""The version of this package, for the code that names it: the ``User-Agent`` of its requests.

It is a constant and no read of the installed package's metadata: a harness may hold a copy of the package that is
not installed, and reading the metadata costs an import of tens of milliseconds. ``pyproject.toml`` holds the same
number, and a test compares the two.
"""

__version__ = "0.20.0"

__all__ = ["__version__"]
