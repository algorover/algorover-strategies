import json
import unittest
from datetime import UTC, datetime
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.double_moving_average_crossover_trading_strategy import (
    DoubleMovingAverageCrossover,
    DoubleMovingAverageCrossoverConfig,
)


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DoubleMovingAverageCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL",
            ),
            fast_period=15,
            slow_period=95,
            ma_type="EMA",
            strategy_tester=True,
            entry_session="2200-1200",
            trade_on_session_start=True,
            fixed_tp_sl=False,
            fixed_take_profit=10.0,
            fixed_stop_loss=10.0,
            warmup_days=2,
        )
        strategy = DoubleMovingAverageCrossover(config)
        self.assertEqual(strategy.config.fast_period, 15)
        self.assertEqual(strategy.config.slow_period, 95)
        self.assertFalse(strategy.config.fixed_tp_sl)

    def test_cross_direction_matches_source(self) -> None:
        self.assertEqual(
            DoubleMovingAverageCrossover._cross_side(1.0, 2.0, 3.0, 2.0),
            OrderSide.BUY,
        )
        self.assertEqual(
            DoubleMovingAverageCrossover._cross_side(3.0, 2.0, 1.0, 2.0),
            OrderSide.SELL,
        )
        self.assertIsNone(
            DoubleMovingAverageCrossover._cross_side(3.0, 2.0, 4.0, 2.0),
        )

    def test_overnight_session_boundaries(self) -> None:
        config = DoubleMovingAverageCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL",
            ),
        )
        strategy = DoubleMovingAverageCrossover(config)
        at_2300 = int(datetime(2026, 8, 20, 23, tzinfo=UTC).timestamp() * 1_000_000_000)
        at_1200 = int(datetime(2026, 8, 20, 12, tzinfo=UTC).timestamp() * 1_000_000_000)
        self.assertTrue(strategy._in_session(at_2300))
        self.assertFalse(strategy._in_session(at_1200))

    def test_recommended_preset_is_consistent_and_loadable(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = DoubleMovingAverageCrossoverConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            fast_period=values["fast_period"],
            slow_period=values["slow_period"],
            ma_type=values["ma_type"],
            strategy_tester=values["strategy_tester"],
            entry_session=values["entry_session"],
            trade_on_session_start=values["trade_on_session_start"],
            fixed_tp_sl=values["fixed_tp_sl"],
            fixed_take_profit=values["fixed_take_profit"],
            fixed_stop_loss=values["fixed_stop_loss"],
            warmup_days=values["warmup_days"],
        )
        DoubleMovingAverageCrossover(config)
        self.assertLess(config.fast_period, config.slow_period)
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_rejects_invalid_period_order_and_session(self) -> None:
        base = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str(
                "BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL",
            ),
        }
        with self.assertRaisesRegex(ValueError, "fast_period"):
            DoubleMovingAverageCrossover(
                DoubleMovingAverageCrossoverConfig(**base, fast_period=95, slow_period=15),
            )
        with self.assertRaisesRegex(ValueError, "entry_session"):
            DoubleMovingAverageCrossover(
                DoubleMovingAverageCrossoverConfig(**base, entry_session="2500-1200"),
            )


if __name__ == "__main__":
    unittest.main()
