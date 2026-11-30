import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import get_type_hints
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity
from nautilus_trader.config import PositiveFloat

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from strategies.cmo_momentum_arbitrage import (
    CmoMomentumArbitrage,
    CmoMomentumArbitrageConfig,
)
from strategies.cmo_momentum_arbitrage.strategy import cmo_signal_state


def _bar(bar_type: BarType, close: float, timestamp: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close:.2f}"),
        low=Price.from_str(f"{close:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=timestamp,
        ts_init=timestamp,
    )


class CmoMomentumArbitrageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")

    def test_new_target_cancels_old_opening_before_rebalance(self) -> None:
        strategy = CmoMomentumArbitrage(CmoMomentumArbitrageConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type, initial_capital=100000, order_fraction=0.3,
        ))
        opening = SimpleNamespace(is_reduce_only=False, side=OrderSide.BUY, is_pending_cancel=False, is_inflight=True)
        cache = SimpleNamespace(orders_open=lambda **_: [opening], orders_inflight=lambda **_: [opening])
        portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False)
        with patch.object(type(strategy), "cache", new_callable=PropertyMock, return_value=cache), \
             patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "cancel_order") as cancel:
            self.assertTrue(strategy._has_pending(-1))
        cancel.assert_called_once_with(opening)

    def test_default_preset_discovery_resolves_config_annotations(self) -> None:
        values = json.loads((Path(__file__).parents[1] / "configs/default.json").read_text(encoding="utf-8"))["strategy"]
        self.assertIs(get_type_hints(CmoMomentumArbitrageConfig, include_extras=True)["top_band"], PositiveFloat)
        config = instantiate_config_class(CmoMomentumArbitrageConfig, values)
        self.assertIsInstance(config.instrument_id, InstrumentId)
        self.assertIsInstance(config.bar_type, BarType)

    def test_signal_returns_to_previous_target_after_reversal_close(self) -> None:
        strategy = CmoMomentumArbitrage(CmoMomentumArbitrageConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type, initial_capital=100000, order_fraction=0.3,
            length=1,
        ))
        strategy._last_target = -1
        state = {"short": True}
        portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: state["short"])
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch("strategies.cmo_momentum_arbitrage.strategy.cmo_signal_state", side_effect=[(100.0, 1), (-100.0, -1)]), \
             patch.object(strategy, "_has_pending", return_value=False), \
             patch.object(strategy, "close_all_positions") as close, \
             patch.object(strategy, "_enter", return_value=True) as enter:
            strategy._advance(_bar(self.bar_type, 100.0, 1), trade=False)
            self.assertEqual(strategy._advance(_bar(self.bar_type, 101.0, 2), trade=True), 1)
            close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
            enter.assert_not_called()
            state["short"] = False
            self.assertEqual(strategy._advance(_bar(self.bar_type, 100.0, 3), trade=True), -1)
            enter.assert_called_once()
            self.assertEqual(strategy._last_target, -1)

    def test_fmz_defaults_and_threshold_direction(self) -> None:
        config = CmoMomentumArbitrageConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            initial_capital=100000,
            order_fraction=0.3,
            length=9,
            top_band=70.0,
            low_band=-70.0,
            trade_reverse=False,
        )
        self.assertEqual(config.length, 9)
        self.assertEqual(config.top_band, 70.0)
        self.assertEqual(config.low_band, -70.0)
        self.assertFalse(config.trade_reverse)

        rising_value, rising_state = cmo_signal_state(
            tuple(float(value) for value in range(100, 110)),
            length=9,
            top_band=70.0,
            low_band=-70.0,
            previous=0,
        )
        falling_value, falling_state = cmo_signal_state(
            tuple(float(value) for value in range(109, 99, -1)),
            length=9,
            top_band=70.0,
            low_band=-70.0,
            previous=1,
        )
        self.assertEqual(rising_value, 100.0)
        self.assertEqual(rising_state, 1)
        self.assertEqual(falling_value, -100.0)
        self.assertEqual(falling_state, -1)

    def test_signal_is_sticky_inside_bands_and_on_flat_window(self) -> None:
        value, state = cmo_signal_state(
            (100.0, 102.0, 101.0),
            length=2,
            top_band=70.0,
            low_band=-70.0,
            previous=-1,
        )
        self.assertAlmostEqual(value or 0.0, 100.0 / 3.0)
        self.assertEqual(state, -1)
        self.assertEqual(
            cmo_signal_state(
                (100.0, 100.0, 100.0),
                length=2,
                top_band=70.0,
                low_band=-70.0,
                previous=1,
            ),
            (None, 1),
        )

    def test_reverse_mode_flips_the_source_position(self) -> None:
        strategy = CmoMomentumArbitrage(
            CmoMomentumArbitrageConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=self.bar_type,
            initial_capital=100000,
            order_fraction=0.3,
                length=2,
                trade_reverse=True,
            ),
        )
        results = [
            strategy._advance(_bar(self.bar_type, close, index), trade=False)
            for index, close in enumerate((100.0, 101.0, 102.0))
        ]
        self.assertEqual(results, [None, None, -1])

    def test_failed_entry_does_not_advance_last_target(self) -> None:
        strategy = CmoMomentumArbitrage(
            CmoMomentumArbitrageConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=self.bar_type,
                initial_capital=100000,
                order_fraction=0.3,
            ),
        )
        portfolio = SimpleNamespace(is_net_long=lambda instrument_id: False, is_net_short=lambda instrument_id: False)
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), patch.object(
            strategy, "_enter", return_value=False
        ):
            self.assertFalse(strategy._rebalance(1, 100.0))
        self.assertIsNone(strategy._last_target)

    def test_reversal_closes_then_retries_from_real_flat_position(self) -> None:
        strategy = CmoMomentumArbitrage(CmoMomentumArbitrageConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type, initial_capital=100000, order_fraction=0.3,
        ))
        state = {"short": True}
        portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: state["short"])
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "close_all_positions") as close, \
             patch.object(strategy, "_enter", side_effect=[False, True]) as enter:
            self.assertFalse(strategy._rebalance(1, 100.0))
            close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
            enter.assert_not_called()
            state["short"] = False
            self.assertFalse(strategy._rebalance(1, 100.0))
            self.assertTrue(strategy._rebalance(1, 100.0))
            self.assertEqual(enter.call_count, 2)


    def test_default_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = CmoMomentumArbitrageConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            initial_capital=strategy_values["initial_capital"],
            length=strategy_values["length"],
            top_band=strategy_values["top_band"],
            low_band=strategy_values["low_band"],
            trade_reverse=strategy_values["trade_reverse"],
            order_fraction=strategy_values["order_fraction"],
            warmup_days=strategy_values["warmup_days"],
        )
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertGreater(config.length, 0)
        self.assertGreater(config.top_band, 0.0)
        self.assertLess(config.low_band, 0.0)
        self.assertGreaterEqual(config.warmup_days * 24, config.length)

    def test_local_discovery(self) -> None:
        self.assertIsNotNone(resolve_strategy("cmo_momentum_arbitrage", strategies_root=Path(__file__).resolve().parents[2]))


if __name__ == "__main__":
    unittest.main()
