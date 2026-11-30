import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_crypto_3ema_atr_rstcf import TvCrypto3EmaAtrRstcf, TvCrypto3EmaAtrRstcfConfig


def _config_from_preset(values: dict) -> TvCrypto3EmaAtrRstcfConfig:
    return TvCrypto3EmaAtrRstcfConfig(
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
        TvCrypto3EmaAtrRstcf(_config_from_preset(preset["strategy"]))

    def test_default_preset_matches_config(self) -> None:
        preset = json.loads((Path(__file__).parents[1] / "configs/default.json").read_text())
        values = preset["strategy"]
        config = _config_from_preset(values)
        self.assertEqual(str(config.instrument_id), values["instrument_id"])
        self.assertEqual(str(config.bar_type), values["bar_type"])

    def test_marketplace_slug(self) -> None:
        manifest = json.loads((Path(__file__).parents[1] / "marketplace.json").read_text())
        from strategies.tv_crypto_3ema_atr_rstcf.strategy import STRATEGY_SLUG
        self.assertEqual(manifest["slug"], STRATEGY_SLUG)
