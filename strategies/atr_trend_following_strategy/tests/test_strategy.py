from __future__ import annotations
import json
from pathlib import Path
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.atr_trend_following_strategy as package
from strategies.atr_trend_following_strategy.strategy import AtrTrendFollowingStrategy
from strategies.atr_trend_following_strategy.strategy import AtrTrendFollowingStrategyConfig
from strategies.atr_trend_following_strategy.strategy import PineAtr
from strategies.atr_trend_following_strategy.strategy import PineEma
from strategies.atr_trend_following_strategy.strategy import crossunder
from strategies.atr_trend_following_strategy.strategy import decide_signal


class AtrTrendFollowingStrategyTests(unittest.TestCase):
    def test_config_preserves_fmz_defaults(self):
        config = AtrTrendFollowingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=10000,
            leverage=1.0,
            order_fraction=0.1,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )

        strategy = AtrTrendFollowingStrategy(config)

        self.assertEqual(config.atr_period, 26)
        self.assertEqual(config.upper_atr_multiplier, 2.618)
        self.assertEqual(config.lower_atr_multiplier, 2.386)
        self.assertEqual(config.order_fraction, 0.1)
        self.assertEqual(config.warmup_days, 23)
        self.assertEqual(strategy.TREND_EMA_PERIOD, 528)

    def test_crossunder_requires_current_below_and_previous_not_below(self):
        self.assertTrue(crossunder(9.0, 10.0, 10.0, 10.0))
        self.assertFalse(crossunder(10.0, 10.0, 11.0, 10.0))
        self.assertFalse(crossunder(9.0, 10.0, 9.0, 10.0))

    def test_uptrend_preserves_counterintuitive_long_entry_and_close(self):
        entry = decide_signal(
            close=95.0,
            trend_ema=90.0,
            bull_level=110.0,
            bear_level=96.0,
            previous_close=97.0,
            previous_bull_level=109.0,
            previous_bear_level=96.0,
        )
        close = decide_signal(
            close=111.0,
            trend_ema=90.0,
            bull_level=110.0,
            bear_level=96.0,
            previous_close=108.0,
            previous_bull_level=109.0,
            previous_bear_level=96.0,
        )

        self.assertEqual(entry.entry_side, OrderSide.BUY)
        self.assertIsNone(entry.close_side)
        self.assertEqual(close.close_side, OrderSide.BUY)
        self.assertIsNone(close.entry_side)

    def test_downtrend_preserves_short_entry_and_close(self):
        entry = decide_signal(
            close=91.0,
            trend_ema=100.0,
            bull_level=90.0,
            bear_level=80.0,
            previous_close=88.0,
            previous_bull_level=89.0,
            previous_bear_level=80.0,
        )
        close = decide_signal(
            close=79.0,
            trend_ema=100.0,
            bull_level=90.0,
            bear_level=80.0,
            previous_close=81.0,
            previous_bull_level=90.0,
            previous_bear_level=80.0,
        )

        self.assertEqual(entry.entry_side, OrderSide.SELL)
        self.assertEqual(close.close_side, OrderSide.SELL)

    def test_equal_trend_value_produces_no_action(self):
        decision = decide_signal(
            close=100.0,
            trend_ema=100.0,
            bull_level=99.0,
            bear_level=101.0,
            previous_close=100.0,
            previous_bull_level=101.0,
            previous_bear_level=99.0,
        )

        self.assertIsNone(decision.entry_side)
        self.assertIsNone(decision.close_side)

    def test_pine_ema_and_atr_initialization(self):
        ema = PineEma(3)
        atr = PineAtr(3)
        for value in (10.0, 11.0, 12.0):
            ema.update(value)
            atr.update(value + 1.0, value - 1.0, value)

        self.assertTrue(ema.initialized)
        self.assertAlmostEqual(ema.value, 11.25)
        self.assertTrue(atr.initialized)
        self.assertAlmostEqual(atr.value, 2.0)

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [AtrTrendFollowingStrategyConfig])
        self.assertEqual(strategies, [AtrTrendFollowingStrategy])

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))["strategy"]


def _sizing_kwargs() -> dict[str, float]:
    return {
        "initial_capital": float(DEFAULTS["initial_capital"]),
        "leverage": float(DEFAULTS["leverage"]),
        "order_fraction": float(DEFAULTS["order_fraction"]),
        "max_total_exposure_fraction": float(DEFAULTS["max_total_exposure_fraction"]),
        "max_equivalent_leverage": float(DEFAULTS["max_equivalent_leverage"]),
    }


class ExposureRejectTests(unittest.TestCase):
    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        equity = float(DEFAULTS["initial_capital"])
        leverage = float(DEFAULTS["leverage"])
        order_fraction = float(DEFAULTS["order_fraction"])
        max_total_exposure_fraction = float(DEFAULTS["max_total_exposure_fraction"])
        max_equivalent_leverage = float(DEFAULTS["max_equivalent_leverage"])
        exposure_cap = equity * max_equivalent_leverage
        order_notional = equity * order_fraction * leverage
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                **_sizing_kwargs(),
                price=100.0,
                contract_multiplier=1.0,
                current_equity=equity,
                current_gross_exposure=exposure_cap - order_notional + 1.0,
                reserved_open_order_exposure=0.0,
            )

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        equity = float(DEFAULTS["initial_capital"])
        leverage = float(DEFAULTS["leverage"])
        order_fraction = float(DEFAULTS["order_fraction"])
        max_total_exposure_fraction = float(DEFAULTS["max_total_exposure_fraction"])
        max_equivalent_leverage = float(DEFAULTS["max_equivalent_leverage"])
        exposure_cap = equity * max_equivalent_leverage
        order_notional = equity * order_fraction * leverage
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                **_sizing_kwargs(),
                price=100.0,
                contract_multiplier=1.0,
                current_equity=equity,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=exposure_cap - order_notional + 1.0,
            )


if __name__ == "__main__":
    unittest.main()
