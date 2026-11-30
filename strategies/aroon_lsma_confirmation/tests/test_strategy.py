import ast
import json
import unittest
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

from strategies.aroon_lsma_confirmation import AroonLsmaConfirmation
from strategies.aroon_lsma_confirmation import AroonLsmaConfirmationConfig
from strategies.aroon_lsma_confirmation.strategy import _aroon_values
from strategies.aroon_lsma_confirmation.strategy import _cross_signals
from strategies.aroon_lsma_confirmation.strategy import _linreg_endpoint


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    price = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


def _decision(*, leverage: float, current_gross_exposure: float, reserved_open_order_exposure: float):
    return capital_fraction_decision(
        initial_capital=100.0,
        leverage=leverage,
        order_fraction=1.0,
        max_total_exposure_fraction=1.0,
        max_equivalent_leverage=leverage,
        price=100.0,
        contract_multiplier=1.0,
        current_equity=100.0,
        current_gross_exposure=current_gross_exposure,
        reserved_open_order_exposure=reserved_open_order_exposure,
    )


class SignalTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = AroonLsmaConfirmationConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            aroon_length=15,
            lsma_length=20,
            initial_capital=100,
            order_fraction=1.0,
            warmup_days=30,
        )
        self.assertEqual(config.aroon_length, 15)
        self.assertEqual(config.lsma_length, 20)
        self.assertEqual(config.order_fraction, 1.0)
        self.assertEqual(config.stop_loss_pct, 8.0)
        self.assertEqual(config.max_hold_bars, 90)

    def test_aroon_uses_length_plus_one_and_most_recent_tie(self) -> None:
        highs = deque([5.0, 4.0, 5.0, 3.0], maxlen=4)
        lows = deque([1.0, 2.0, 3.0, 4.0], maxlen=4)
        self.assertEqual(_aroon_values(highs, lows, 3), (200.0 / 3.0, 0.0))

    def test_cross_signals_preserve_long_only_entry_and_exit(self) -> None:
        entry, exit_ = _cross_signals(
            previous_upper=20.0,
            previous_lower=80.0,
            upper=90.0,
            lower=10.0,
            close=105.0,
            lsma=100.0,
        )
        self.assertTrue(entry)
        self.assertFalse(exit_)
        entry, exit_ = _cross_signals(
            previous_upper=90.0,
            previous_lower=10.0,
            upper=20.0,
            lower=80.0,
            close=95.0,
            lsma=100.0,
        )
        self.assertFalse(entry)
        self.assertTrue(exit_)

    def test_lsma_matches_linear_endpoint(self) -> None:
        values = deque([1.0, 2.0, 3.0, 4.0], maxlen=4)
        self.assertAlmostEqual(_linreg_endpoint(values, 4), 4.0)


class PackageTests(unittest.TestCase):
    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        instrument_id = InstrumentId.from_str(strategy_values["instrument_id"])
        bar_type = BarType.from_str(strategy_values["bar_type"])
        config = AroonLsmaConfirmationConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            aroon_length=strategy_values["aroon_length"],
            lsma_length=strategy_values["lsma_length"],
            initial_capital=strategy_values["initial_capital"],
            order_fraction=strategy_values["order_fraction"],
            stop_loss_pct=strategy_values["stop_loss_pct"],
            max_hold_bars=strategy_values["max_hold_bars"],
            warmup_days=strategy_values["warmup_days"],
        )
        self.assertEqual(config.instrument_id, bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days, max(config.aroon_length + 1, config.lsma_length))
        self.assertEqual(preset["backtest"]["markets"][0]["bar_type"], str(bar_type))

    def test_package_exports_strategy_pair(self) -> None:
        self.assertIs(AroonLsmaConfirmationConfig.__name__, "AroonLsmaConfirmationConfig")
        self.assertTrue(issubclass(AroonLsmaConfirmationConfig, object))
        instance = AroonLsmaConfirmation(
            AroonLsmaConfirmationConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100,
                order_fraction=1.0,
            ),
        )
        self.assertIsInstance(instance, AroonLsmaConfirmation)

    def test_leverage_scales_target_notional(self) -> None:
        one = _decision(leverage=1.0, current_gross_exposure=0.0, reserved_open_order_exposure=0.0)
        two = _decision(leverage=2.0, current_gross_exposure=0.0, reserved_open_order_exposure=0.0)
        self.assertAlmostEqual(two.target_notional, one.target_notional * 2.0)

    def test_existing_position_or_reserved_order_rejects_second_opening(self) -> None:
        with self.assertRaises(OrderSizingError):
            _decision(leverage=1.0, current_gross_exposure=80.0, reserved_open_order_exposure=0.0)
        with self.assertRaises(OrderSizingError):
            _decision(leverage=1.0, current_gross_exposure=0.0, reserved_open_order_exposure=80.0)

    def test_capital_fraction_decision_requires_explicit_exposure_args(self) -> None:
        source = Path(__file__).resolve().parents[1] / "strategy.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("capital_fraction_decision")
        ]
        self.assertTrue(calls)
        required = {"current_equity", "current_gross_exposure", "reserved_open_order_exposure"}
        for call in calls:
            self.assertTrue(required.issubset({keyword.arg for keyword in call.keywords}))

    def test_long_stop_hits_close_reduce_only_without_entry_sizing(self) -> None:
        strategy = AroonLsmaConfirmation(
            AroonLsmaConfirmationConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100,
                order_fraction=1.0,
                stop_loss_pct=5.0,
                max_hold_bars=100,
            ),
        )
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._advance = lambda bar: (True, False)
        strategy._entry_price = 100.0
        strategy._hold_bars = 1
        entered: list[object] = []
        strategy._quantity = lambda price: entered.append(price) or (_ for _ in ()).throw(
            AssertionError("exit used entry sizing")
        )
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_make_bar(94.0, index=1))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(strategy._entry_price, 0.0)
        self.assertEqual(entered, [])


if __name__ == "__main__":
    unittest.main()
