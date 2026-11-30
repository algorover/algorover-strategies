import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import instantiate_config_class, resolve_strategy


class PackageTest(unittest.TestCase):
    def test_default_strategy_and_markets(self):
        package = Path(__file__).resolve().parents[1]
        manifest = json.loads((package / "marketplace.json").read_text(encoding="utf-8"))
        preset = json.loads((package / "configs/default.json").read_text(encoding="utf-8"))
        descriptor = resolve_strategy(package.name, strategies_root=package.parent)
        config = instantiate_config_class(descriptor.config_cls, preset["strategy"])
        strategy = descriptor.strategy_cls(config)
        instruments = getattr(config, "instrument_ids", None) or [config.instrument_id]

        self.assertIsInstance(strategy, descriptor.strategy_cls)
        self.assertEqual(manifest["slug"], "nr-20261125-xs-turnover-persistence")
        self.assertEqual({str(item) for item in instruments}, {row["instrument_id"] for row in preset["backtest"]["markets"]})
