import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
import strategies.dual_moving_average_crossover_rsi_momentum as package
from strategies.dual_moving_average_crossover_rsi_momentum import (
    DualMovingAverageCrossoverRsiMomentum,
    DualMovingAverageCrossoverRsiMomentumConfig,
)
from strategies.dual_moving_average_crossover_rsi_momentum.strategy import (
    _PineRsi,
    crossover,
    crossunder,
    signal_from_values,
)


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])



class PackageTests(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(
            package.__all__,
            [
                "DualMovingAverageCrossoverRsiMomentum",
                "DualMovingAverageCrossoverRsiMomentumConfig",
            ],
        )
        resolved = resolve_strategy("dual_moving_average_crossover_rsi_momentum")
        self.assertIsNotNone(resolved)

    def test_source_defaults_construct_explicitly(self) -> None:
        config = DualMovingAverageCrossoverRsiMomentumConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_length=9,
            slow_length=21,
            rsi_length=14,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
            warmup_days=22,
        )
        strategy = DualMovingAverageCrossoverRsiMomentum(config)
        self.assertEqual(int(strategy.config.fast_length), 9)
        self.assertEqual(int(strategy.config.slow_length), 21)
        self.assertEqual(int(strategy.config.rsi_length), 14)
        self.assertEqual(float(strategy.config.rsi_overbought), 70.0)
        self.assertEqual(float(strategy.config.rsi_oversold), 30.0)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        instrument_id = InstrumentId.from_str(values.pop("instrument_id"))
        bar_type = BarType.from_str(values.pop("bar_type"))
        config = DualMovingAverageCrossoverRsiMomentumConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **values,
        )
        market = payload["backtest"]["markets"][0]
        self.assertLess(config.fast_length, config.slow_length)
        self.assertLess(config.rsi_oversold, config.rsi_overbought)
        self.assertGreaterEqual(config.warmup_days, config.slow_length)
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])

    def test_cross_helpers_match_pine_cross_semantics(self) -> None:
        self.assertTrue(crossover(2.0, 2.0, 2.1, 2.0))
        self.assertFalse(crossover(1.9, 2.0, 2.0, 2.0))
        self.assertTrue(crossunder(2.0, 2.0, 1.9, 2.0))
        self.assertFalse(crossunder(2.1, 2.0, 2.0, 2.0))

    def test_signal_direction_and_rsi_filters_match_source(self) -> None:
        self.assertEqual(
            signal_from_values(1.0, 2.0, 3.0, 2.0, 69.9, 70.0, 30.0),
            OrderSide.BUY,
        )
        self.assertIsNone(
            signal_from_values(1.0, 2.0, 3.0, 2.0, 70.0, 70.0, 30.0)
        )
        self.assertEqual(
            signal_from_values(3.0, 2.0, 1.0, 2.0, 30.1, 70.0, 30.0),
            OrderSide.SELL,
        )
        self.assertIsNone(
            signal_from_values(3.0, 2.0, 1.0, 2.0, 30.0, 70.0, 30.0)
        )

    def test_rsi_uses_wilder_seed_and_extremes(self) -> None:
        rising = _PineRsi(3)
        values = [rising.update(value) for value in (1.0, 2.0, 3.0, 4.0)]
        self.assertEqual(values, [None, None, None, 100.0])
        falling = _PineRsi(3)
        values = [falling.update(value) for value in (4.0, 3.0, 2.0, 1.0)]
        self.assertEqual(values, [None, None, None, 0.0])

    def test_invalid_parameter_order_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "fast_length"):
            DualMovingAverageCrossoverRsiMomentum(
                DualMovingAverageCrossoverRsiMomentumConfig(
                    instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str(
                        "ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"
                    ),
                    fast_length=21,
                    slow_length=9,
                )
            )


if __name__ == "__main__":
    unittest.main()
