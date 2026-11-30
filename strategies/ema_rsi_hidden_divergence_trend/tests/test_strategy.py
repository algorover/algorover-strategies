import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity
from nautilus_trader.trading.strategy import Strategy

import strategies.ema_rsi_hidden_divergence_trend as package
from strategies.ema_rsi_hidden_divergence_trend import EmaRsiHiddenDivergenceTrend
from strategies.ema_rsi_hidden_divergence_trend import EmaRsiHiddenDivergenceTrendConfig
from strategies.ema_rsi_hidden_divergence_trend.strategy import _StochKd
from strategies.ema_rsi_hidden_divergence_trend.strategy import _is_hidden_bullish


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    timestamp = index * 60_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 10:.2f}"),
        low=Price.from_str(f"{close - 10:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=timestamp,
        ts_init=timestamp,
    )


class StrategyTests(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [EmaRsiHiddenDivergenceTrendConfig])
        self.assertEqual(strategies, [EmaRsiHiddenDivergenceTrend])

    def test_fmz_defaults_construct_explicitly(self):
        config = EmaRsiHiddenDivergenceTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            ema_fast_length=50,
            ema_slow_length=250,
            stoch_length=4,
            stoch_smooth_k=3,
            stoch_smooth_d=4,
            rsi_length=14,
            pivot_left=19,
            pivot_right=1,
            range_upper=20,
            range_lower=4,
            profit_factor=1.6,
            stop_lookback=38,
            order_fraction=0.10,
            warmup_days=1,
        )
        strategy = EmaRsiHiddenDivergenceTrend(config)
        self.assertEqual(strategy.config.ema_slow_length, 250)
        self.assertEqual(strategy.config.profit_factor, 1.6)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = EmaRsiHiddenDivergenceTrendConfig(
            instrument_id=InstrumentId.from_str(values.pop("instrument_id")),
            bar_type=BarType.from_str(values.pop("bar_type")),
            **values,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertLess(config.ema_fast_length, config.ema_slow_length)
        self.assertLessEqual(config.range_lower, config.range_upper)

    def test_hidden_bullish_requires_lower_oscillator_and_higher_price_low(self):
        self.assertTrue(_is_hidden_bullish(28, 105, 35, 100, 8, 4, 20))
        self.assertFalse(_is_hidden_bullish(36, 105, 35, 100, 8, 4, 20))
        self.assertFalse(_is_hidden_bullish(28, 95, 35, 100, 8, 4, 20))
        self.assertFalse(_is_hidden_bullish(28, 105, 35, 100, 3, 4, 20))

    def test_stochastic_cross_matches_inclusive_source_comparison(self):
        stochastic = _StochKd(1, 1, 2)
        stochastic.update(100, 0, 80)
        stochastic.update(100, 0, 20)
        stochastic.update(100, 0, 80)
        self.assertTrue(stochastic.crossed_up())

    def test_synthetic_bars_initialize_signal_pipeline(self):
        strategy = EmaRsiHiddenDivergenceTrend(
            EmaRsiHiddenDivergenceTrendConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
            ),
        )
        result = None
        price = 50000.0
        for index in range(320):
            price += 12.0 if index % 7 else -30.0
            result = strategy._advance(_bar(price, index + 1), trade=True)
        self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
