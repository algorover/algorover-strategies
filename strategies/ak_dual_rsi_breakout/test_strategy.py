from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from strategies.ak_dual_rsi_breakout import AKDualRSIBreakout
from strategies.ak_dual_rsi_breakout import AKDualRSIBreakoutConfig


class AKDualRSIBreakoutTest(unittest.TestCase):
    def test_discovery_resolves_one_config_and_strategy(self) -> None:
        descriptor = resolve_strategy("ak_dual_rsi_breakout", strategies_root=Path(__file__).resolve().parents[1])

        self.assertIs(descriptor.config_cls, AKDualRSIBreakoutConfig)
        self.assertIs(descriptor.strategy_cls, AKDualRSIBreakout)
        self.assertTrue(issubclass(descriptor.config_cls, StrategyConfig))
        self.assertTrue(issubclass(descriptor.strategy_cls, Strategy))

    def test_config_and_indicators_use_source_defaults(self) -> None:
        config = AKDualRSIBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
        )
        strategy = AKDualRSIBreakout(config)

        self.assertEqual(config.rsi_period, 2)
        self.assertEqual(config.fast_sma_period, 5)
        self.assertEqual(config.slow_sma_period, 200)
        self.assertEqual(config.rsi_oversold, 5.0)
        self.assertEqual(config.rsi_overbought, 90.0)
        self.assertEqual(config.order_fraction, 0.10)
        self.assertEqual(strategy.rsi.period, 2)

    def test_long_signal_preserves_strict_source_conditions(self) -> None:
        side = AKDualRSIBreakout._entry_side(
            close=105.0,
            fast_sma=110.0,
            slow_sma=100.0,
            rsi=4.9,
            oversold=5.0,
            overbought=90.0,
        )

        self.assertEqual(side, OrderSide.BUY)
        self.assertIsNone(
            AKDualRSIBreakout._entry_side(
                close=105.0,
                fast_sma=110.0,
                slow_sma=100.0,
                rsi=5.0,
                oversold=5.0,
                overbought=90.0,
            ),
        )

    def test_short_signal_preserves_strict_source_conditions(self) -> None:
        side = AKDualRSIBreakout._entry_side(
            close=95.0,
            fast_sma=90.0,
            slow_sma=100.0,
            rsi=90.1,
            oversold=5.0,
            overbought=90.0,
        )

        self.assertEqual(side, OrderSide.SELL)
        self.assertIsNone(
            AKDualRSIBreakout._entry_side(
                close=95.0,
                fast_sma=90.0,
                slow_sma=100.0,
                rsi=90.0,
                oversold=5.0,
                overbought=90.0,
            ),
        )

    def test_gap_relationship_is_required(self) -> None:
        self.assertIsNone(
            AKDualRSIBreakout._entry_side(
                close=111.0,
                fast_sma=110.0,
                slow_sma=100.0,
                rsi=1.0,
                oversold=5.0,
                overbought=90.0,
            ),
        )


if __name__ == "__main__":
    unittest.main()
