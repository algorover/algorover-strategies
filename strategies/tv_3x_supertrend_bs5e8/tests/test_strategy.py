import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_3x_supertrend_bs5e8 import Tv3xSupertrendBs5e8Strategy, Tv3xSupertrendBs5e8StrategyConfig


def _config_from_preset(values: dict) -> Tv3xSupertrendBs5e8StrategyConfig:
    return Tv3xSupertrendBs5e8StrategyConfig(
        instrument_id=InstrumentId.from_str(values["instrument_id"]),
        bar_type=BarType.from_str(values["bar_type"]),
        initial_capital=float(values.get("initial_capital", 100000.0)),
        leverage=float(values.get("leverage", 1.0)),
        order_fraction=float(values.get("order_fraction", 0.1)),
        max_equivalent_leverage=float(values.get("max_equivalent_leverage", 10.0)),
        max_total_exposure_fraction=float(values.get("max_total_exposure_fraction", 0.36)),
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        preset = json.loads((Path(__file__).parents[1] / "configs/default.json").read_text())
        Tv3xSupertrendBs5e8Strategy(_config_from_preset(preset["strategy"]))

    def test_default_preset_matches_config(self) -> None:
        preset = json.loads((Path(__file__).parents[1] / "configs/default.json").read_text())
        values = preset["strategy"]
        config = _config_from_preset(values)
        self.assertEqual(str(config.instrument_id), values["instrument_id"])
        self.assertEqual(str(config.bar_type), values["bar_type"])

    def test_marketplace_slug(self) -> None:
        manifest = json.loads((Path(__file__).parents[1] / "marketplace.json").read_text())
        from strategies.tv_3x_supertrend_bs5e8.strategy import STRATEGY_SLUG
        self.assertEqual(manifest["slug"], STRATEGY_SLUG)
