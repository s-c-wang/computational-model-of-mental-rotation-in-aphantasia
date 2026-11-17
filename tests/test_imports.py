"""Every module of the package imports (catches syntax and import errors in code no other test reaches)."""
import importlib
import pkgutil

import pytest

import mrmodel

NAMES = sorted(m.name for m in pkgutil.walk_packages(mrmodel.__path__, prefix="mrmodel."))


@pytest.mark.parametrize("name", NAMES)
def test_module_imports(name):
    importlib.import_module(name)
