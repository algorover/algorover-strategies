import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.triple_ema_trailing_stop import TripleEmaTrailingStop
from strategies.triple_ema_trailing_stop import TripleEmaTrailingStopConfig
from strategies.triple_ema_trailing_stop.strategy import _entry_direction
from strategies.triple_ema_trailing_stop.strategy import _next_stop


class SignalTests(unittest.TestCase):
    def test_long_signal_requires_cross_alignment_and_buffer(self):
        side = _entry_direction(9.0, 10.0, 12.0, 11.0, 8.0, 101.0, 100.0, 0.5)
        self.assertEqual(side, OrderSide.BUY)
        self.assertIsNone(
            _entry_direction(9.0, 10.0, 12.0, 11.0, 8.0, 100.5, 100.0, 0.5)
        )

    def test_short_signal_preserves_source_direction(self):
        side = _entry_direction(
            101.0,
            100.0,
            98.0,
            99.0,
            102.0,
            98.0,
            100.0,
            0.5,
        )
        self.assertEqual(side, OrderSide.SELL)

    def test_trailing_stop_preserves_long_short_asymmetry(self):
        long_stop = _next_stop(OrderSide.BUY, 101.5, 100.0, 99.0, 1.0, 1.3)
        short_stop = _next_stop(OrderSide.SELL, 98.9, 100.0, 101.0, 1.0, 1.3)
        self.assertAlmostEqual(long_stop, 100.2)
        self.assertAlmostEqual(short_stop, 100.2)
        self.assertEqual(
            _next_stop(OrderSide.SELL, 99.1, 100.0, 101.0, 1.0, 1.3),
            101.0,
        )


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = TripleEmaTrailingStopConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"
            ),
            ema_fast=5,
            ema_middle=20,
            ema_slow=50,
            stop_loss_ticks=100,
            trailing_stop_ticks=130,
            buffer_ticks=15,
            initial_capital=50000.0,
            order_fraction=0.001223,
            max_total_exposure_fraction=0.0015,
        )
        strategy = TripleEmaTrailingStop(config)
        self.assertEqual(strategy.config.ema_fast, 5)
        self.assertEqual(strategy.config.stop_loss_ticks, 100)
        self.assertEqual(strategy.config.trailing_stop_ticks, 130)
        self.assertEqual(strategy.config.buffer_ticks, 15)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = dict(preset["strategy"])
        config = TripleEmaTrailingStopConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        TripleEmaTrailingStop(config)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertFalse(preset["backtest"]["download"])

    def test_local_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "triple_ema_trailing_stop",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, TripleEmaTrailingStop)
        self.assertIs(descriptor.config_cls, TripleEmaTrailingStopConfig)

    def test_package_exports_exactly_one_strategy_pair(self):
        from strategies import triple_ema_trailing_stop as package

        self.assertEqual(
            package.__all__,
            ["TripleEmaTrailingStop", "TripleEmaTrailingStopConfig"],
        )

    def test_marketplace_manifest_keeps_assigned_identity(self):
        path = Path(__file__).parents[1] / "marketplace.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["slug"], "triple-ema-trailing-stop")


if __name__ == "__main__":
    unittest.main()
