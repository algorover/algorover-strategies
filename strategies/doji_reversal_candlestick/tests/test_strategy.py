from __future__ import annotations

import ast
import json
from pathlib import Path
from types import MethodType
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.doji_reversal_candlestick as package
import strategies.doji_reversal_candlestick.strategy as module
from strategies.doji_reversal_candlestick.strategy import DojiReversalCandlestick
from strategies.doji_reversal_candlestick.strategy import DojiReversalCandlestickConfig
from strategies.doji_reversal_candlestick.strategy import DojiDecision
from strategies.doji_reversal_candlestick.strategy import DojiState
from strategies.doji_reversal_candlestick.strategy import doji_decision


class DojiReversalCandlestickTests(unittest.TestCase):
    def test_explicit_config_uses_fmz_source_defaults(self):
        config = DojiReversalCandlestickConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )

        self.assertEqual(config.take_profit_pips, 10.0)
        self.assertEqual(config.stop_loss_pips, 10.0)
        self.assertEqual(config.min_body_pips, 0.5)
        self.assertEqual(config.warmup_days, 1)

    def test_long_signal_is_emitted_once_due_to_source_final_comparisons(self):
        decision = doji_decision(
            state=DojiState(closes=(90.0, 95.0)),
            open_price=100.0,
            high=101.0,
            low=99.0,
            close=100.0,
            take_profit_pips=10.0,
            stop_loss_pips=10.0,
            min_body_pips=0.5,
        )

        self.assertTrue(decision.enter_long)
        self.assertFalse(decision.enter_short)
        self.assertEqual(decision.state.short_entry_price, 0.0)
        next_decision = doji_decision(
            state=decision.state,
            open_price=100.5,
            high=102.0,
            low=100.0,
            close=101.0,
            take_profit_pips=10.0,
            stop_loss_pips=10.0,
            min_body_pips=0.5,
        )
        self.assertTrue(next_decision.close_all)

    def test_short_signal_persists_until_fixed_take_profit(self):
        signal = doji_decision(
            state=DojiState(closes=(110.0, 105.0)),
            open_price=100.0,
            high=101.0,
            low=99.0,
            close=100.0,
            take_profit_pips=10.0,
            stop_loss_pips=10.0,
            min_body_pips=0.5,
        )
        self.assertTrue(signal.enter_short)
        self.assertEqual(signal.state.short_entry_price, 100.0)

        exit_bar = doji_decision(
            state=signal.state,
            open_price=95.0,
            high=96.0,
            low=89.0,
            close=92.0,
            take_profit_pips=10.0,
            stop_loss_pips=10.0,
            min_body_pips=0.5,
        )
        self.assertTrue(exit_bar.enter_short)
        self.assertEqual(exit_bar.state.short_entry_price, 0.0)

        close_command = doji_decision(
            state=exit_bar.state,
            open_price=92.0,
            high=94.0,
            low=91.0,
            close=93.0,
            take_profit_pips=10.0,
            stop_loss_pips=10.0,
            min_body_pips=0.5,
        )
        self.assertTrue(close_command.close_all)

    def test_near_doji_does_not_replace_exact_equality_requirement(self):
        decision = doji_decision(
            state=DojiState(closes=(90.0, 95.0)),
            open_price=100.0,
            high=101.0,
            low=99.0,
            close=100.1,
            take_profit_pips=10.0,
            stop_loss_pips=10.0,
            min_body_pips=0.5,
        )

        self.assertTrue(decision.close_all)

    def test_recommended_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        config = DojiReversalCandlestickConfig(
            **{
                **strategy,
                "instrument_id": InstrumentId.from_str(strategy["instrument_id"]),
                "bar_type": BarType.from_str(strategy["bar_type"]),
            }
        )
        DojiReversalCandlestick(config)
        venue = preset["backtest"]["venues"]["BINANCE"]
        self.assertEqual(config.initial_capital, venue["starting_balance"])
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)
        manifest = json.loads((path.parents[1] / "marketplace.json").read_text(encoding="utf-8"))
        self.assertEqual(config.leverage, manifest["execution_profile"]["default_leverage"])
        definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
        self.assertEqual(definitions.keys(), strategy.keys())
        self.assertEqual(definitions["max_equivalent_leverage"]["role"], "public_runtime")
        self.assertEqual(definitions["max_total_exposure_fraction"]["role"], "strategy_private")
        self.assertIs(definitions["max_total_exposure_fraction"]["editable"], False)

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.warmup_days, 0)
        self.assertEqual(
            preset["backtest"]["markets"][0]["bar_type"],
            strategy["bar_type"],
        )

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [DojiReversalCandlestickConfig])
        self.assertEqual(strategies, [DojiReversalCandlestick])


def _config(**overrides):
    values = dict(
        instrument_id="SOLUSDT-PERP.BINANCE",
        initial_capital=10000.0,
        leverage=1.0,
        order_fraction=0.0077,
        max_equivalent_leverage=1.0,
        max_total_exposure_fraction=0.018,
        protective_stop_pct=10.0,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _instrument():
    return SimpleNamespace(
        multiplier=2.0,
        min_quantity=0.01,
        min_notional=1.0,
        make_qty=lambda raw, round_down: int(raw * 100) / 100,
    )


def _snapshot(equity=10000.0, gross=0.0, reserved=0.0):
    return SimpleNamespace(
        current_equity=equity,
        current_gross_exposure=gross,
        reserved_open_order_exposure=reserved,
    )


def _event(capsys_output: str) -> dict:
    lines = [line for line in capsys_output.splitlines() if line.startswith("EDGE_EVENT ")]
    return json.loads(lines[-1].removeprefix("EDGE_EVENT "))


class _Price:
    def __init__(self, value):
        self._value = value

    def as_double(self):
        return self._value


def _bar(high=101.0, low=99.0, close=100.0):
    return SimpleNamespace(
        bar_type="signal", open=_Price(close), high=_Price(high), low=_Price(low), close=_Price(close)
    )


class _Harness:
    """Fake Runtime surface that records strategy commands."""

    def __init__(self, *, positions=(), pending=(), decision=None, config=None):
        self.actions = []
        self.config = config or _config()
        self.signal_bar_type = "signal"
        self.instrument = _instrument()
        self.portfolio = object()
        self._positions = list(positions)
        self._pending = list(pending)
        self._state = DojiState(short_entry_price=0.0)
        self._exit_pending = False
        self._decision = decision or DojiDecision(False, False, True, DojiState())
        self.cache = SimpleNamespace(
            positions_open=lambda **kw: list(self._positions),
            orders_open=lambda **kw: list(self._pending),
            orders_inflight=lambda **kw: [],
        )
        self.order_factory = SimpleNamespace(market=lambda **kw: kw)
        for name in ("_continue_exit", "_has_pending", "_entry_quantity"):
            setattr(self, name, MethodType(getattr(DojiReversalCandlestick, name), self))

    def _evaluate(self, bar):
        return self._decision

    def cancel_all_orders(self, instrument_id):
        self.actions.append(("cancel", instrument_id))

    def close_all_positions(self, instrument_id, reduce_only):
        self.actions.append(("close", instrument_id, reduce_only))

    def submit_order(self, order):
        self.actions.append(("submit", order["order_side"], order["quantity"]))


def _position(*, is_long, avg=100.0, quantity=50.0):
    return SimpleNamespace(is_long=is_long, is_short=not is_long, avg_px_open=avg, quantity=quantity)


class ManagedSizingTests(unittest.TestCase):
    def _size(self, strategy, snapshot, price=100.0):
        with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
            quantity = DojiReversalCandlestick._entry_quantity(strategy, price)
        reader.assert_called_once_with(
            strategy.portfolio, strategy.cache, [strategy.config.instrument_id], fallback_price=price
        )
        return quantity

    def test_approval_is_linear_in_leverage_with_contract_multiplier(self):
        from contextlib import redirect_stdout
        import io

        quantities = []
        for leverage in (1.0, 2.0):
            strategy = SimpleNamespace(
                config=_config(leverage=leverage, max_equivalent_leverage=5.0),
                portfolio=object(), cache=object(), instrument=_instrument(),
            )
            out = io.StringIO()
            with redirect_stdout(out):
                quantities.append(self._size(strategy, _snapshot()))
            event = _event(out.getvalue())
            self.assertEqual(event["event"], "order_sizing.approved")
            self.assertEqual(event["strategy_slug"], "doji-reversal-candlestick")
        # 10000 x leverage x 0.0077 / (100 x multiplier 2), rounded down to 0.01
        self.assertEqual(quantities, [0.38, 0.77])

    def _assert_rejected(self, snapshot):
        from contextlib import redirect_stdout
        import io

        strategy = SimpleNamespace(
            config=_config(), portfolio=object(), cache=object(), instrument=_instrument()
        )
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertIsNone(self._size(strategy, snapshot))
        event = _event(out.getvalue())
        self.assertEqual(event["event"], "order_sizing.rejected")
        self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")
        self.assertEqual(event["error"]["effect"], "known_no_effect")
        self.assertIs(event["error"]["retry_safe"], False)
        self.assertEqual(event["error"]["recovery"], "correct_input")

    def test_rejects_when_existing_position_fills_envelope(self):
        self._assert_rejected(_snapshot(gross=10000.0))

    def test_rejects_when_reserved_opening_order_fills_envelope(self):
        self._assert_rejected(_snapshot(reserved=10000.0))

    def test_rejects_after_equity_loss(self):
        # Existing exposure occupies the reduced current-equity cap.
        self._assert_rejected(_snapshot(equity=4000.0, gross=4000.0))

    def test_every_sizing_call_passes_explicit_exposure_snapshot(self):
        source = Path(module.__file__).read_text(encoding="utf-8")
        calls = [
            node for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "capital_fraction_decision"
        ]
        self.assertTrue(calls)
        for call in calls:
            self.assertLessEqual(
                {"current_equity", "current_gross_exposure",
                 "reserved_open_order_exposure", "max_equivalent_leverage"},
                {keyword.arg for keyword in call.keywords},
            )


class OrderPathTests(unittest.TestCase):
    def test_protective_stop_cancels_closes_reduce_only_and_latches(self):
        position = _position(is_long=True, avg=100.0)
        long_signal = DojiDecision(True, False, False, DojiState())
        strategy = _Harness(positions=[position], decision=long_signal)
        DojiReversalCandlestick.on_bar(strategy, _bar(high=100.0, low=89.0, close=90.0))
        self.assertEqual(
            strategy.actions,
            [("cancel", "SOLUSDT-PERP.BINANCE"), ("close", "SOLUSDT-PERP.BINANCE", True)],
        )
        self.assertTrue(strategy._exit_pending)

        # Close not yet filled: keep closing, never open.
        strategy.actions.clear()
        DojiReversalCandlestick.on_bar(strategy, _bar(high=95.0, low=94.0, close=94.5))
        self.assertEqual(
            strategy.actions,
            [("cancel", "SOLUSDT-PERP.BINANCE"), ("close", "SOLUSDT-PERP.BINANCE", True)],
        )

        # Flat but an order still pending: remain latched without submitting.
        strategy.actions.clear()
        strategy._positions = []
        strategy._pending = [object()]
        DojiReversalCandlestick.on_bar(strategy, _bar())
        self.assertEqual(strategy.actions, [("cancel", "SOLUSDT-PERP.BINANCE")])
        self.assertTrue(strategy._exit_pending)

        strategy._pending = []
        strategy.actions.clear()
        strategy._decision = DojiDecision(False, False, True, DojiState())
        DojiReversalCandlestick.on_bar(strategy, _bar())
        self.assertFalse(strategy._exit_pending)
        self.assertNotIn("submit", [action[0] for action in strategy.actions])

    def test_protective_stop_clears_persistent_short_signal(self):
        position = _position(is_long=False, avg=100.0)
        short_state = DojiState(closes=(100.0, 100.0), short_entry_price=100.0)
        strategy = _Harness(positions=[position], decision=DojiDecision(False, True, False, short_state))
        strategy._state = short_state
        DojiReversalCandlestick.on_bar(strategy, _bar(high=111.0, low=105.0, close=110.0))
        self.assertEqual(strategy._state.short_entry_price, 0.0)
        self.assertIn(("close", "SOLUSDT-PERP.BINANCE", True), strategy.actions)

    def test_stop_not_hit_keeps_aligned_position(self):
        position = _position(is_long=True, avg=100.0)
        strategy = _Harness(positions=[position], decision=DojiDecision(True, False, False, DojiState()))
        DojiReversalCandlestick.on_bar(strategy, _bar(high=101.0, low=91.0))
        self.assertEqual(strategy.actions, [])

    def test_signal_close_is_reduce_only(self):
        strategy = _Harness(positions=[_position(is_long=True)])
        DojiReversalCandlestick.on_bar(strategy, _bar())
        self.assertEqual(strategy.actions, [("close", "SOLUSDT-PERP.BINANCE", True)])

    def test_reversal_counts_open_opposite_position_and_rejects_over_envelope(self):
        short = _position(is_long=False, avg=100.0, quantity=50.0)
        strategy = _Harness(positions=[short], decision=DojiDecision(True, False, False, DojiState()))
        # Old short still occupies the full current-equity cap at sizing time.
        with patch.object(module, "account_exposure_snapshot", return_value=_snapshot(gross=10000.0)):
            DojiReversalCandlestick.on_bar(strategy, _bar())
        self.assertEqual(strategy.actions, [("close", "SOLUSDT-PERP.BINANCE", True)])

    def test_reversal_opens_only_the_new_target_with_old_gross_counted(self):
        from nautilus_trader.model.enums import OrderSide

        short = _position(is_long=False, avg=100.0, quantity=0.38)
        strategy = _Harness(positions=[short], decision=DojiDecision(True, False, False, DojiState()))
        with patch.object(module, "account_exposure_snapshot", return_value=_snapshot(gross=76.0)):
            DojiReversalCandlestick.on_bar(strategy, _bar())
        self.assertEqual(
            strategy.actions,
            [("close", "SOLUSDT-PERP.BINANCE", True), ("submit", OrderSide.BUY, 0.38)],
        )

    def test_pending_order_blocks_new_entry(self):
        strategy = _Harness(pending=[object()], decision=DojiDecision(True, False, False, DojiState()))
        with patch.object(module, "account_exposure_snapshot") as reader:
            DojiReversalCandlestick.on_bar(strategy, _bar())
        reader.assert_not_called()
        self.assertEqual(strategy.actions, [])

    def test_flat_entry_submits_managed_quantity(self):
        from nautilus_trader.model.enums import OrderSide

        strategy = _Harness(decision=DojiDecision(False, True, False, DojiState()))
        with patch.object(module, "account_exposure_snapshot", return_value=_snapshot()):
            DojiReversalCandlestick.on_bar(strategy, _bar())
        self.assertEqual(strategy.actions, [("submit", OrderSide.SELL, 0.38)])


class InvalidConfigTests(unittest.TestCase):
    def _build(self, **overrides):
        values = dict(
            instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        values.update(overrides)
        return DojiReversalCandlestick(DojiReversalCandlestickConfig(**values))

    def test_order_fraction_above_envelope_is_rejected(self):
        with self.assertRaises(ValueError):
            self._build(order_fraction=0.05, max_total_exposure_fraction=0.018)

    def test_protective_stop_bounds_are_enforced(self):
        with self.assertRaises(ValueError):
            self._build(protective_stop_pct=100.0)
        with self.assertRaises(Exception):
            self._build(protective_stop_pct=0.0)

    def test_leverage_below_one_is_rejected(self):
        with self.assertRaises(ValueError):
            self._build(leverage=0.5)


if __name__ == "__main__":
    unittest.main()
