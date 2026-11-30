from __future__ import annotations

import inspect
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.runtime_events import decode_runtime_event, encode_order_sizing_rejection

from strategies.atr_adjustable_trailing_stop_loss import __all__
from strategies.atr_adjustable_trailing_stop_loss.strategy import AtrAdjustableTrailingStopLossConfig
from strategies.atr_adjustable_trailing_stop_loss.strategy import AtrAdjustableTrailingStopLossStrategy
from strategies.atr_adjustable_trailing_stop_loss.strategy import AtrHighestStop
from strategies.atr_adjustable_trailing_stop_loss.strategy import crossover_direction
from strategies.atr_adjustable_trailing_stop_loss.strategy import reversal_order_quantity


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL")


def _config(**overrides) -> AtrAdjustableTrailingStopLossConfig:
    values = {
        "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        "bar_type": BAR_TYPE,
        "initial_capital": 100_000,
        "leverage": 10.0,
        "order_fraction": 0.3,
        "max_total_exposure_fraction": 0.3,
        "max_equivalent_leverage": 10.0,
    }
    values.update(overrides)
    return AtrAdjustableTrailingStopLossConfig(**values)


def _bar(close: float, *, index: int) -> Bar:
    price = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=Quantity.from_str("1.000"),
        ts_event=index,
        ts_init=index,
    )


class SourceIndicatorTest(unittest.TestCase):
    def test_stop_is_highest_of_derived_values_after_both_warmups(self) -> None:
        indicator = AtrHighestStop(atr_period=2, hhv_period=3, multiplier=1.0)
        self.assertIsNone(indicator.update(11.0, 9.0, 10.0))
        self.assertIsNone(indicator.update(13.0, 10.0, 12.0))
        self.assertIsNone(indicator.update(14.0, 12.0, 13.0))
        self.assertEqual(indicator.update(15.0, 13.0, 14.0), 12.875)
        self.assertEqual(indicator.update(14.0, 11.0, 12.0), 12.875)

    def test_reset_requires_full_warmup_again(self) -> None:
        indicator = AtrHighestStop(atr_period=1, hhv_period=1, multiplier=2.0)
        self.assertEqual(indicator.update(12.0, 10.0, 11.0), 8.0)
        indicator.reset()
        self.assertEqual(indicator.update(15.0, 12.0, 14.0), 9.0)


class SourceLifecycleTest(unittest.TestCase):
    def test_signals_require_source_crosses(self) -> None:
        self.assertEqual(crossover_direction(99.0, 100.0, 101.0, 100.0), 1)
        self.assertEqual(crossover_direction(101.0, 100.0, 99.0, 100.0), -1)
        self.assertEqual(crossover_direction(101.0, 100.0, 102.0, 100.0), 0)
        self.assertEqual(crossover_direction(None, None, 101.0, 100.0), 0)

    def test_equality_can_start_a_cross_on_the_next_bar(self) -> None:
        self.assertEqual(crossover_direction(100.0, 100.0, 101.0, 100.0), 1)
        self.assertEqual(crossover_direction(100.0, 100.0, 99.0, 100.0), -1)

    def test_reversal_quantity_closes_then_opens_source_size(self) -> None:
        self.assertEqual(
            reversal_order_quantity(
                current_side=-1,
                signal=1,
                configured_quantity=1.0,
                open_quantity=1.0,
            ),
            2.0,
        )
        self.assertEqual(
            reversal_order_quantity(
                current_side=1,
                signal=1,
                configured_quantity=1.0,
                open_quantity=1.0,
            ),
            0.0,
        )

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(
            __all__,
            ["AtrAdjustableTrailingStopLossConfig", "AtrAdjustableTrailingStopLossStrategy"],
        )

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "atr_adjustable_trailing_stop_loss",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(resolved.strategy_cls.__name__, "AtrAdjustableTrailingStopLossStrategy")
        self.assertEqual(resolved.config_cls.__name__, "AtrAdjustableTrailingStopLossConfig")


class ManagedSizingTest(unittest.TestCase):
    def test_leverage_scales_target_notional(self) -> None:
        base = capital_fraction_decision(
            initial_capital=100_000.0, leverage=1.0, order_fraction=0.3,
            max_total_exposure_fraction=0.3, max_equivalent_leverage=1.0,
            price=100.0, contract_multiplier=1.0, current_equity=100_000.0,
            current_gross_exposure=0.0, reserved_open_order_exposure=0.0,
        )
        leveraged = capital_fraction_decision(
            initial_capital=100_000.0, leverage=10.0, order_fraction=0.3,
            max_total_exposure_fraction=0.3, max_equivalent_leverage=10.0,
            price=100.0, contract_multiplier=1.0, current_equity=100_000.0,
            current_gross_exposure=0.0, reserved_open_order_exposure=0.0,
        )
        self.assertAlmostEqual(leveraged.target_notional, base.target_notional * 10.0)

    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        with self.assertRaises(OrderSizingError) as ctx:
            capital_fraction_decision(
                initial_capital=100_000.0, leverage=10.0, order_fraction=0.3,
                max_total_exposure_fraction=0.3, max_equivalent_leverage=10.0,
                price=100.0, contract_multiplier=1.0, current_equity=100_000.0,
                current_gross_exposure=1000000.0, reserved_open_order_exposure=0.0,
            )
        payload = decode_runtime_event(
            encode_order_sizing_rejection(
                strategy_slug="atr-adjustable-trailing-stop-loss",
                error=ctx.exception,
                instrument_id="BTCUSDT-PERP.BINANCE",
            ),
        )
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")

    def test_reserved_opening_order_rejects_additional_opening_notional(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100_000.0, leverage=10.0, order_fraction=0.3,
                max_total_exposure_fraction=0.3, max_equivalent_leverage=10.0,
                price=100.0, contract_multiplier=1.0, current_equity=100_000.0,
                current_gross_exposure=0.0, reserved_open_order_exposure=1000000.0,
            )

    def test_trailing_exit_is_reduce_only_not_entry_sizing(self) -> None:
        strategy = AtrAdjustableTrailingStopLossStrategy(_config())
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._qty = lambda price: (_ for _ in ()).throw(AssertionError("exit used entry sizing"))
        closed: list[tuple[object, dict[str, object]]] = []
        entered: list[tuple[int, float]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        strategy._enter = lambda signal, price: entered.append((signal, price))
        strategy._previous_close = 101.0
        strategy._previous_stop = 100.0
        strategy.stop_line.update = lambda **kwargs: 100.0
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy._process_bar(_bar(99.0, index=2), allow_orders=True)
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(entered, [(-1, 99.0)])

    def test_exits_do_not_call_entry_sizing(self) -> None:
        source = inspect.getsource(AtrAdjustableTrailingStopLossStrategy._process_bar)
        self.assertIn("reduce_only=True", source)
        self.assertNotIn("capital_fraction_decision", source)
        qty_source = inspect.getsource(AtrAdjustableTrailingStopLossStrategy._qty)
        self.assertIn("sizing_snapshot", qty_source)


if __name__ == "__main__":
    unittest.main()
