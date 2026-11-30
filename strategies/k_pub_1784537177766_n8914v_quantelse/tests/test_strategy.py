import json
import importlib.util
import unittest
from pathlib import Path

class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        path = Path(__file__).parents[1] / 'strategy.py'
        spec = importlib.util.spec_from_file_location('migrated_strategy', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        values = json.loads((Path(__file__).parents[1] / 'configs/default.json').read_text())['strategy']
        getattr(module, 'KPub1784537177766N8914vQuantelseConfig')(**values)

if __name__ == '__main__':
    unittest.main()
