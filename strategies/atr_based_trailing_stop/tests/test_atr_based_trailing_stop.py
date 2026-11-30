import unittest
from pathlib import Path


def load_tests(loader, tests, pattern):
    return loader.discover(str(Path(__file__).parent), pattern="test_strategy.py")


if __name__ == "__main__":
    unittest.main()
