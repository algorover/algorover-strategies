import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_liquidity_market_structure import DynamicLiquidityMarketStructure
from strategies.dynamic_liquidity_market_structure import DynamicLiquidityMarketStructureConfig


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _config(**overrides) -> DynamicLiquidityMarketStructureConfig:
    values = {
        "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        "bar_type": BAR_TYPE,
        "mode": "Both",
        "enable_take_profit": True,
        "stop_loss_pips": 10,
        "take_profit_pips": 20,
        "upper_liquidity_lookback": 10,
        "lower_liquidity_lookback": 10,
    }
    values.update(overrides)
    return DynamicLiquidityMarketStructureConfig(**values)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        strategy = DynamicLiquidityMarketStructure(_config())
        self.assertEqual(strategy.config.mode, "Both")
        self.assertTrue(strategy.config.enable_take_profit)
        self.assertEqual(strategy.config.stop_loss_pips, 10)
        self.assertEqual(strategy.config.take_profit_pips, 20)
        self.assertEqual(strategy.config.upper_liquidity_lookback, 10)
        self.assertEqual(strategy.config.lower_liquidity_lookback, 10)

    def test_internal_shifts_follow_prior_opposite_candle_levels(self):
        strategy = DynamicLiquidityMarketStructure(_config())
        first = strategy._advance_prices(open_px=10, high=11, low=8, close=9, trade=True)
        second = strategy._advance_prices(open_px=9, high=13, low=9, close=12, trade=True)
        third = strategy._advance_prices(open_px=12, high=14, low=12, close=13, trade=True)
        fourth = strategy._advance_prices(open_px=13, high=14, low=7, close=8, trade=True)

        self.assertEqual(first, {"bullish": False, "bearish": False})
        self.assertEqual(second, {"bullish": True, "bearish": False})
        self.assertFalse(third["bearish"])
        self.assertEqual(fourth, {"bullish": False, "bearish": True})

    def test_historical_bars_seed_state_without_signals(self):
        strategy = DynamicLiquidityMarketStructure(_config())
        result = strategy._advance_prices(open_px=10, high=11, low=8, close=9, trade=False)
        self.assertIsNone(result)
        live = strategy._advance_prices(open_px=9, high=13, low=9, close=12, trade=True)
        self.assertTrue(live["bullish"])

    def test_close_based_stop_and_take_profit_use_tick_distances(self):
        strategy = DynamicLiquidityMarketStructure(_config())
        strategy.instrument = SimpleNamespace(
            price_increment=SimpleNamespace(as_double=lambda: 0.1),
        )  # type: ignore[assignment]
        strategy._entry_price = 100.0
        no_signal = {"bullish": False, "bearish": False}

        self.assertTrue(strategy._should_exit(no_signal, 99.0, is_long=True, is_short=False))
        self.assertTrue(strategy._should_exit(no_signal, 102.0, is_long=True, is_short=False))
        self.assertTrue(strategy._should_exit(no_signal, 101.0, is_long=False, is_short=True))
        self.assertTrue(strategy._should_exit(no_signal, 98.0, is_long=False, is_short=True))
        self.assertFalse(strategy._should_exit(no_signal, 100.5, is_long=True, is_short=False))

    def test_opposing_signal_exits_without_direction_change(self):
        strategy = DynamicLiquidityMarketStructure(_config())
        signals = {"bullish": False, "bearish": True}
        self.assertTrue(strategy._should_exit(signals, 100.0, is_long=True, is_short=False))

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = DynamicLiquidityMarketStructureConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            **{key: value for key, value in strategy_values.items() if key not in {"instrument_id", "bar_type"}},
        )

        self.assertIsInstance(config, DynamicLiquidityMarketStructureConfig)
        self.assertTrue(strategy_values["bar_type"].startswith(f'{strategy_values["instrument_id"]}-'))
        self.assertGreater(config.warmup_days, 0)
        self.assertGreater(config.order_fraction, 0)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "dynamic_liquidity_market_structure",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DynamicLiquidityMarketStructure)
        self.assertIs(descriptor.config_cls, DynamicLiquidityMarketStructureConfig)


if __name__ == "__main__":
    unittest.main()
