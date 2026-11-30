import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy
from strategies.stochastic_moving_average import (
    StochasticMovingAverage,
    StochasticMovingAverageConfig,
)
from strategies.stochastic_moving_average.strategy import (
    _entry_signals,
    _stochastic_zone,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 10.0:.2f}"),
        low=Price.from_str(f"{close - 10.0:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class StochasticMovingAverageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = StochasticMovingAverageConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            activate_longs=True,
            activate_shorts=True,
            risk_reward=1.0,
            risk_equity_enabled=False,
            risk_percent_equity=1.0,
            risk_usd_enabled=False,
            risk_usd=1000.0,
            fixed_notional=100.0,
            atr_multiplier=1.0,
            atr_length=14,
            stochastic_k_length=14,
            stochastic_d_length=3,
            stochastic_overbought=80.0,
            stochastic_oversold=20.0,
            stochastic_lookback=0,
            stochastic_all_required=False,
            fast_ema_length=21,
            slow_ema_length=50,
            warmup_days=3,
        )
        strategy = StochasticMovingAverage(config)
        self.assertEqual(strategy.config.fast_ema_length, 21)
        self.assertEqual(strategy.config.fixed_notional, 100.0)

    def test_long_and_short_signal_directions(self) -> None:
        long_signal = _entry_signals(
            current_k=15.0,
            previous_k=8.0,
            current_d=12.0,
            previous_d=10.0,
            stochastic_values=[15.0],
            oversold=20.0,
            overbought=80.0,
            all_required=False,
            fast_ema=105.0,
            slow_ema=100.0,
            close=102.0,
            activate_longs=True,
            activate_shorts=True,
        )
        short_signal = _entry_signals(
            current_k=85.0,
            previous_k=92.0,
            current_d=88.0,
            previous_d=90.0,
            stochastic_values=[85.0],
            oversold=20.0,
            overbought=80.0,
            all_required=False,
            fast_ema=95.0,
            slow_ema=100.0,
            close=98.0,
            activate_longs=True,
            activate_shorts=True,
        )
        self.assertEqual(long_signal, (True, False))
        self.assertEqual(short_signal, (False, True))

    def test_source_lookback_assignment_semantics(self) -> None:
        self.assertTrue(
            _stochastic_zone([10.0, 30.0], 20.0, below=True, all_required=False),
        )
        self.assertFalse(
            _stochastic_zone([10.0, 30.0], 20.0, below=True, all_required=True),
        )

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        settings = document["strategy"]
        config = StochasticMovingAverageConfig(
            instrument_id=InstrumentId.from_str(settings.pop("instrument_id")),
            bar_type=BarType.from_str(settings.pop("bar_type")),
            **settings,
        )
        StochasticMovingAverage(config)
        market = document["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_ema_length)

    def test_discovery_and_synthetic_warmup(self) -> None:
        resolved = resolve_strategy("stochastic_moving_average", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(resolved.strategy_cls, StochasticMovingAverage)
        self.assertIs(resolved.config_cls, StochasticMovingAverageConfig)
        config = StochasticMovingAverageConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = StochasticMovingAverage(config)
        for index in range(80):
            strategy._advance(_bar(50000.0 + index, index + 1), trade=False)
        self.assertIsNotNone(strategy._last_atr)


if __name__ == "__main__":
    unittest.main()
