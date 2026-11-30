from __future__ import annotations
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.atr_trend_following_standard_deviation_channel as package
from strategies.atr_trend_following_standard_deviation_channel.strategy import AtrTrendFollowingStandardDeviationChannel
from strategies.atr_trend_following_standard_deviation_channel.strategy import AtrTrendFollowingStandardDeviationChannelConfig
from strategies.atr_trend_following_standard_deviation_channel.strategy import update_source_state


class AtrTrendFollowingStandardDeviationChannelTests(unittest.TestCase):
    def test_explicit_config_uses_representable_fmz_defaults(self):
        config = AtrTrendFollowingStandardDeviationChannelConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            atr_period=11,
            atr_multiplier=0.5,
            initial_capital=100000,
            order_fraction=0.025,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
            warmup_days=5,
        )
        strategy = AtrTrendFollowingStandardDeviationChannel(config)

        self.assertEqual(config.atr_period, 11)
        self.assertEqual(config.atr_multiplier, 0.5)
        self.assertEqual(config.order_fraction, 0.025)
        self.assertEqual(repr(strategy.atr), "AverageTrueRange(11, WILDER, True, 0.0)")

    def test_recursive_stop_matches_source_branches(self):
        first = update_source_state(close=100.0, atr=10.0, atr_multiplier=0.5, previous=None)
        rising = update_source_state(close=103.0, atr=10.0, atr_multiplier=0.5, previous=first)
        falling = update_source_state(close=90.0, atr=10.0, atr_multiplier=0.5, previous=rising)

        self.assertEqual(first.trailing_stop, 95.0)
        self.assertEqual(rising.trailing_stop, 98.0)
        self.assertEqual(falling.trailing_stop, 95.0)

    def test_crossovers_preserve_inverted_source_direction(self):
        above = update_source_state(close=100.0, atr=10.0, atr_multiplier=0.5, previous=None)
        crossed_down = update_source_state(close=90.0, atr=10.0, atr_multiplier=0.5, previous=above)
        crossed_up = update_source_state(close=101.0, atr=10.0, atr_multiplier=0.5, previous=crossed_down)

        self.assertEqual(crossed_down.position_direction, 1)
        self.assertEqual(crossed_up.position_direction, -1)

    def test_direction_persists_without_a_new_cross(self):
        above = update_source_state(close=100.0, atr=10.0, atr_multiplier=0.5, previous=None)
        crossed_down = update_source_state(close=90.0, atr=10.0, atr_multiplier=0.5, previous=above)
        continued_below = update_source_state(close=88.0, atr=10.0, atr_multiplier=0.5, previous=crossed_down)

        self.assertEqual(continued_below.position_direction, 1)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = AtrTrendFollowingStandardDeviationChannelConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            atr_period=strategy_data["atr_period"],
            atr_multiplier=strategy_data["atr_multiplier"],
            initial_capital=strategy_data["initial_capital"],
            leverage=strategy_data["leverage"],
            order_fraction=strategy_data["order_fraction"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
            max_equivalent_leverage=strategy_data["max_equivalent_leverage"],
            warmup_days=strategy_data["warmup_days"],
        )

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.atr_period, 0)
        self.assertGreater(config.atr_multiplier, 0.0)
        self.assertGreater(config.warmup_days * 6, config.atr_period * 2 - 1)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], strategy_data["bar_type"])

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [AtrTrendFollowingStandardDeviationChannelConfig])
        self.assertEqual(strategies, [AtrTrendFollowingStandardDeviationChannel])

    def test_local_discovery_resolves_strategy(self):
        resolved = resolve_strategy(
            "atr_trend_following_standard_deviation_channel",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(resolved.strategy_cls, AtrTrendFollowingStandardDeviationChannel)
        self.assertIs(resolved.config_cls, AtrTrendFollowingStandardDeviationChannelConfig)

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
