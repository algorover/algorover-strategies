import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_wma_dual_exit_trailing_stop import (
    EmaWmaDualExitTrailingStop,
    EmaWmaDualExitTrailingStopConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.1f}"),
        high=Price.from_str(f"{close + 1.0:.1f}"),
        low=Price.from_str(f"{close - 1.0:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_int(10),
        ts_event=ts,
        ts_init=ts,
    )


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = EmaWmaDualExitTrailingStopConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL",
            ),
            ema_period=10,
            wma_period=20,
            pip_units=20.0,
            tick_multiplier=10.0,
            first_exit_fraction=0.01,
            buy_enabled=True,
            sell_enabled=True,
        )
        strategy = EmaWmaDualExitTrailingStop(config)
        self.assertEqual(config.ema_period, 10)
        self.assertEqual(config.wma_period, 20)
        self.assertEqual(config.pip_units, 20.0)
        self.assertIsInstance(strategy, EmaWmaDualExitTrailingStop)

    def test_crossover_signal_direction(self):
        config = EmaWmaDualExitTrailingStopConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL",
            ),
            ema_period=2,
            wma_period=3,
        )
        strategy = EmaWmaDualExitTrailingStop(config)
        signals = [
            strategy._advance(_bar(value, index + 1), trade=True)
            for index, value in enumerate([3, 2, 1, 4])
        ]
        self.assertEqual(signals[-1], (True, False))

    def test_nine_base_bars_form_one_signal_bar(self):
        config = EmaWmaDualExitTrailingStopConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL",
            ),
        )
        strategy = EmaWmaDualExitTrailingStop(config)
        five_minutes_ns = 5 * 60 * 1_000_000_000
        results = [
            strategy._aggregate_bar(_bar(100.0 + index, (index + 1) * five_minutes_ns))
            for index in range(9)
        ]
        self.assertTrue(all(item is None for item in results[:8]))
        self.assertEqual(results[-1].open.as_double(), 100.0)
        self.assertEqual(results[-1].close.as_double(), 108.0)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = preset["strategy"]
        config = EmaWmaDualExitTrailingStopConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            ema_period=strategy_data["ema_period"],
            wma_period=strategy_data["wma_period"],
            pip_units=strategy_data["pip_units"],
            tick_multiplier=strategy_data["tick_multiplier"],
            first_exit_fraction=strategy_data["first_exit_fraction"],
            buy_enabled=strategy_data["buy_enabled"],
            sell_enabled=strategy_data["sell_enabled"],
            warmup_days=strategy_data["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(
            preset["backtest"]["markets"][0]["bar_type"],
            strategy_data["bar_type"],
        )


if __name__ == "__main__":
    unittest.main()
