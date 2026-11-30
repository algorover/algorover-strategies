import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_moving_average_macd_crossover_date_adjustable_quantitative_trading_strategy import (
    DualMovingAverageMacdCrossoverConfig,
    DualMovingAverageMacdCrossoverStrategy,
)
from strategies.dual_moving_average_macd_crossover_date_adjustable_quantitative_trading_strategy.strategy import (
    _MacdSmaSignal,
    _crossed_over,
    _crossed_under,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = DualMovingAverageMacdCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_length=8,
            slow_length=16,
            signal_length=11,
            stop_loss_pct=0.01,
            take_profit_pct=0.02,
        )
        strategy = DualMovingAverageMacdCrossoverStrategy(config)
        self.assertEqual(strategy.config.fast_length, 8)
        self.assertEqual(strategy.config.slow_length, 16)
        self.assertEqual(strategy.config.signal_length, 11)
        self.assertAlmostEqual(strategy.config.stop_loss_pct, 0.01)
        self.assertAlmostEqual(strategy.config.take_profit_pct, 0.02)

    def test_macd_uses_sma_signal_and_detects_crosses(self) -> None:
        indicator = _MacdSmaSignal(8, 16, 11)
        for close in [100.0] * 11:
            indicator.update(close)
        self.assertTrue(indicator.initialized)
        self.assertEqual(indicator.value, 0.0)
        self.assertEqual(indicator.signal, 0.0)

        indicator.update(110.0)
        self.assertGreater(indicator.value, indicator.signal)
        self.assertTrue(_crossed_over(0.0, 0.0, indicator.value, indicator.signal))
        self.assertTrue(_crossed_under(1.0, 0.5, 0.0, 0.5))

    def test_strategy_emits_long_entry_and_opposite_cross_exit(self) -> None:
        config = DualMovingAverageMacdCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DualMovingAverageMacdCrossoverStrategy(config)
        for close in [100.0] * 12:
            signal = strategy._advance(close, trade=True)
        self.assertIsNone(signal)
        self.assertEqual(strategy._advance(110.0, trade=True), "buy")

        exit_signal = None
        for close in [90.0] * 20:
            exit_signal = strategy._advance(close, trade=True)
            if exit_signal == "sell":
                break
        self.assertEqual(exit_signal, "sell")

    def test_percent_bracket_levels(self) -> None:
        config = DualMovingAverageMacdCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DualMovingAverageMacdCrossoverStrategy(config)
        strategy._set_bracket(100.0)
        self.assertEqual(strategy._stop_price, 99.0)
        self.assertEqual(strategy._take_profit_price, 102.0)
        self.assertTrue(strategy._bracket_hit(high=101.0, low=98.9))
        self.assertTrue(strategy._bracket_hit(high=102.1, low=100.0))
        self.assertFalse(strategy._bracket_hit(high=101.9, low=99.1))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_payload = payload["strategy"]
        config = DualMovingAverageMacdCrossoverConfig(
            instrument_id=InstrumentId.from_str(strategy_payload["instrument_id"]),
            bar_type=BarType.from_str(strategy_payload["bar_type"]),
            fast_length=strategy_payload["fast_length"],
            slow_length=strategy_payload["slow_length"],
            signal_length=strategy_payload["signal_length"],
            stop_loss_pct=strategy_payload["stop_loss_pct"],
            take_profit_pct=strategy_payload["take_profit_pct"],
            initial_capital=strategy_payload["initial_capital"],
            leverage=strategy_payload["leverage"],
            order_fraction=strategy_payload["order_fraction"],
            max_equivalent_leverage=strategy_payload["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_payload["max_total_exposure_fraction"],
            warmup_days=strategy_payload["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

        manifest = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
        self.assertEqual(manifest["slug"], "dual-moving-average-macd-crossover-date-adjustable-quantitative-trading-strategy")
        self.assertEqual(manifest["markets"]["timeframes"], ["1-day"])


if __name__ == "__main__":
    unittest.main()
