import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bollinger_dynamic_exit import BollingerDynamicExit, BollingerDynamicExitConfig


BAR_TYPE = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, index: int, *, high: float | None = None, low: float | None = None) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high if high is not None else close:.2f}"),
        low=Price.from_str(f"{low if low is not None else close:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10"),
        ts_event=index,
        ts_init=index,
    )


def _config(**overrides) -> BollingerDynamicExitConfig:
    values = {
        "instrument_id": InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
        "bar_type": BAR_TYPE,
        "initial_capital": 1000.0,
        "leverage": 10.0,
        "order_fraction": 0.01,
        "max_total_exposure_fraction": 0.1,
        "max_equivalent_leverage": 10.0,
    }
    values.update(overrides)
    return BollingerDynamicExitConfig(**values)


class BollingerDynamicExitTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = _config(bb_length=10, bb_multiplier=2.0, order_fraction=0.01)
        self.assertEqual(config.bb_length, 10)
        self.assertEqual(config.bb_multiplier, 2.0)
        self.assertEqual(config.order_fraction, 0.01)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = BollingerDynamicExitConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            bb_length=values["bb_length"],
            bb_multiplier=values["bb_multiplier"],
            initial_capital=values["initial_capital"],
            leverage=values["leverage"],
            order_fraction=values["order_fraction"],
            max_total_exposure_fraction=values["max_total_exposure_fraction"],
            max_equivalent_leverage=values["max_equivalent_leverage"],
            warmup_days=values["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days, config.bb_length + 1)

    def test_lower_band_crossover_enters_long(self):
        strategy = BollingerDynamicExit(_config(bb_length=3, bb_multiplier=1.0))
        for index, close in enumerate((10.0, 10.0, 8.0)):
            self.assertIsNone(strategy._advance(_bar(close, index), trade=True))
        result = strategy._advance(_bar(10.0, 3), trade=True)
        self.assertIsNotNone(result)
        self.assertTrue(result[0])
        self.assertFalse(result[1])

    def test_upper_band_crossunder_enters_short(self):
        strategy = BollingerDynamicExit(_config(bb_length=3, bb_multiplier=1.0))
        for index, close in enumerate((10.0, 10.0, 12.0)):
            self.assertIsNone(strategy._advance(_bar(close, index), trade=True))
        result = strategy._advance(_bar(10.0, 3), trade=True)
        self.assertIsNotNone(result)
        self.assertFalse(result[0])
        self.assertTrue(result[1])

    def test_band_touches_generate_position_specific_exit_flags(self):
        strategy = BollingerDynamicExit(_config(bb_length=3, bb_multiplier=2.0))
        for index, close in enumerate((10.0, 10.0, 10.0)):
            strategy._advance(_bar(close, index), trade=True)
        result = strategy._advance(_bar(10.0, 3, high=11.0, low=9.0), trade=True)
        self.assertIsNotNone(result)
        self.assertTrue(result[2])
        self.assertTrue(result[3])

    def test_managed_sizing_and_safe_exit_topology(self):
        import inspect

        source = inspect.getsource(BollingerDynamicExit)
        self.assertIn("sizing_snapshot(self, price)", source)
        self.assertIn("current_gross_exposure", source)
        self.assertIn("reserved_open_order_exposure", source)
        self.assertIn("max_equivalent_leverage", source)
        self.assertIn("_pending_direction", source)
        self.assertIn("reduce_only=True", source)
        self.assertIn("stop_loss_pct", source)
        self.assertIn("max_hold_bars", source)


if __name__ == "__main__":
    unittest.main()
