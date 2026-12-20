#!/usr/bin/env python3
"""Run the whole lab test suite without external dependencies.

Most tests are unittest-style; tests/test_os_fs.py is pytest-style, so a
minimal raises/fixture shim is injected before importing it.
"""
import contextlib
import inspect
import sys
import types
import unittest


class _Raises:
    def __init__(self, exc):
        self.exc = exc
        self.value = None

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if et is None:
            raise AssertionError(f"expected {self.exc} to be raised")
        if issubclass(et, self.exc):
            self.value = ev
            return True
        return False


def _install_pytest_shim():
    shim = types.ModuleType("pytest")
    shim.raises = _Raises
    shim.fixture = lambda f=None, **kw: (f if f else (lambda g: g))
    sys.modules.setdefault("pytest", shim)


def main():
    _install_pytest_shim()
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for name in ["test_storage", "test_sql", "test_optimizer", "test_txn",
                 "test_replication", "test_os_sched_mem", "test_cli_web"]:
        suite.addTests(loader.loadTestsFromName(f"tests.{name}"))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    ok = result.wasSuccessful()
    total = result.testsRun

    import tests.test_os_fs as os_fs
    passed = failed = 0
    for name, fn in sorted(vars(os_fs).items()):
        if name.startswith("test_") and callable(fn):
            try:
                if "fs" in inspect.signature(fn).parameters:
                    fn(os_fs.fs())
                else:
                    fn()
                passed += 1
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"FAIL {name}: {e!r}")
    print(f"test_os_fs: {passed} passed, {failed} failed")
    total += passed + failed
    print(f"TOTAL: {total} tests, {'OK' if ok and not failed else 'FAILED'}")
    return 0 if ok and not failed else 1


if __name__ == "__main__":
    sys.exit(main())
