from __future__ import annotations
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.atr_volatility_channel.strategy import AtrVolatilityChannel
from strategies.atr_volatility_channel.strategy import AtrVolatilityChannelConfig
from strategies.atr_volatility_channel.strategy import channel_action


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def make_config(**overrides) -> AtrVolatilityChannelConfig:
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "atr_period": 200,
        "channel_multiplier": 4.0,
        "stop_loss_pct": 2.0,
        "initial_capital": 100000,
        "order_fraction": 0.1,
        "warmup_days": 34,
    }
    values.update(overrides)
    return AtrVolatilityChannelConfig(**values)


class AtrVolatilityChannelTests(unittest.TestCase):
    def test_fmz_defaults_construct_strategy(self) -> None:
        strategy = AtrVolatilityChannel(make_config())
        self.assertEqual(strategy.config.atr_period, 200)
        self.assertEqual(float(strategy.config.channel_multiplier), 4.0)
        self.assertEqual(float(strategy.config.stop_loss_pct), 2.0)

    def test_breakouts_open_and_reverse_in_source_direction(self) -> None:
        common = {
            "high": 110.0,
            "low": 100.0,
            "close": 105.0,
            "upper_band": 120.0,
            "lower_band": 90.0,
            "entry_high": 110.0,
            "entry_low": 95.0,
            "position_high": 0.0,
            "position_low": 0.0,
            "rolling_high": 130.0,
            "rolling_low": 80.0,
            "entry_price": 0.0,
            "channel_multiplier": 4.0,
            "stop_loss_pct": 2.0,
        }
        self.assertEqual(channel_action(**common, is_long=False, is_short=False), "enter_long")
        self.assertEqual(channel_action(**common, is_long=False, is_short=True), "reverse_long")
        common.update(high=105.0, low=95.0, entry_high=110.0)
        self.assertEqual(channel_action(**common, is_long=False, is_short=False), "enter_short")
        self.assertEqual(channel_action(**common, is_long=True, is_short=False), "reverse_short")

    def test_fixed_stops_match_fmz_percentages(self) -> None:
        common = {
            "upper_band": 120.0,
            "lower_band": 80.0,
            "entry_high": 107.0,
            "entry_low": 93.0,
            "position_high": 107.0,
            "position_low": 93.0,
            "rolling_high": 130.0,
            "rolling_low": 70.0,
            "entry_price": 100.0,
            "channel_multiplier": 4.0,
            "stop_loss_pct": 2.0,
        }
        self.assertEqual(
            channel_action(high=107.0, low=99.0, close=98.0, is_long=True, is_short=False, **common),
            "exit",
        )
        self.assertEqual(
            channel_action(high=101.0, low=93.0, close=102.0, is_long=False, is_short=True, **common),
            "exit",
        )

    def test_floating_exit_requires_source_profit_activation(self) -> None:
        common = {
            "high": 107.0,
            "low": 99.0,
            "close": 106.0,
            "upper_band": 107.0,
            "lower_band": 93.0,
            "entry_high": 120.0,
            "entry_low": 90.0,
            "position_high": 107.0,
            "position_low": 99.0,
            "rolling_high": 120.0,
            "rolling_low": 80.0,
            "entry_price": 100.0,
            "is_long": True,
            "is_short": False,
            "channel_multiplier": 4.0,
            "stop_loss_pct": 2.0,
        }
        self.assertIsNone(channel_action(**common))
        common.update(position_high=108.0, close=107.0)
        self.assertEqual(channel_action(**common), "exit")

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = AtrVolatilityChannelConfig(**values)
        strategy = AtrVolatilityChannel(config)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(
            config.warmup_days * 86400,
            config.atr_period * int(config.channel_multiplier) * 3600,
        )
        self.assertIsInstance(strategy, AtrVolatilityChannel)

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "atr_volatility_channel",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, AtrVolatilityChannel)
        self.assertIs(descriptor.config_cls, AtrVolatilityChannelConfig)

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
