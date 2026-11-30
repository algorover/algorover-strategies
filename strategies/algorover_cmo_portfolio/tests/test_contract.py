"""Contract tests for one ten-sleeve portfolio package."""
import importlib
import json
import types
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from nautilus_trader.model.data import BarSpecification, BarType
from nautilus_trader.model.enums import BarAggregation, OrderSide, PriceType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import instantiate_config_class, resolve_strategy

NAME = Path(__file__).resolve().parents[1].name
execution = importlib.import_module(f"strategies.{NAME}.execution")
signals = importlib.import_module(f"strategies.{NAME}.signals")


def ten_config(**changes):
    ids = [InstrumentId.from_str(f"COIN{i}.BINANCE") for i in range(10)]
    bars = [BarType(i, BarSpecification(1, BarAggregation.HOUR, PriceType.LAST)) for i in ids]
    values = dict(
        instrument_ids=ids, bar_types=bars, family="dpo", signal_parameters={"n": 14},
        initial_capital=100000, order_fraction=0.95, max_equivalent_leverage=1,
        max_total_exposure_fraction=1, leverage=1,
    )
    values.update(changes)
    return execution.BaseConfig(**values)


class ImportTests(unittest.TestCase):
    def test_default_preset_resolves_ten_sleeves(self):
        root = Path(__file__).resolve().parents[3]
        descriptor = resolve_strategy(NAME, strategies_root=root / "strategies")
        preset = json.loads((root / "strategies" / NAME / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(descriptor.config_cls, preset["strategy"])
        strategy = descriptor.strategy_cls(config)
        self.assertEqual(len(strategy.sleeves), 10)
        self.assertEqual(descriptor.strategy_cls.__module__, f"strategies.{NAME}.strategy")


class RiskTests(unittest.TestCase):
    def test_sleeves_never_borrow_or_compound_above_cap(self):
        self.assertEqual(execution.entry_budget(11000, 10000, 0.95, 100000, 0, 1), 9500)
        self.assertEqual(execution.entry_budget(8000, 10000, 0.95, 100000, 0, 1), 7600)
        self.assertEqual(execution.entry_budget(10000, 10000, 0.95, 100000, 98000, 1), 2000)
        self.assertEqual(execution.entry_budget(-1, 10000, 0.95, 100000, 0, 1), 0)

    def test_opening_decision_uses_explicit_exposure(self):
        common = dict(
            initial_capital=100000, leverage=1, order_fraction=0.95,
            max_total_exposure_fraction=1, max_equivalent_leverage=1,
            sleeve_cash=10000, sleeve_cap=10000, price=100, contract_multiplier=1,
        )
        decision = execution.opening_decision(
            current_equity=100000, current_gross_exposure=0, reserved_open_order_exposure=0, **common,
        )
        self.assertEqual(decision.target_notional, 9500)
        self.assertEqual(decision.current_gross_exposure, 0)
        self.assertEqual(decision.reserved_open_order_exposure, 0)
        shrunk = execution.opening_decision(
            current_equity=100000, current_gross_exposure=90000, reserved_open_order_exposure=8000, **common,
        )
        self.assertEqual(shrunk.target_notional, 2000)
        lower = execution.opening_decision(
            current_equity=5000, current_gross_exposure=0, reserved_open_order_exposure=0, **common,
        )
        self.assertEqual(lower.target_notional, 5000)
        self.assertLess(lower.target_notional, decision.target_notional)
        self.assertIsNone(execution.opening_decision(
            current_equity=100000, current_gross_exposure=100000, reserved_open_order_exposure=0, **common,
        ))

    def test_long_short_stops_round_outward(self):
        self.assertEqual(execution.protective_prices(100, 1.23, 1.5, 3, 0.1, 1), (98.1, 103.7))
        self.assertEqual(execution.protective_prices(100, 1.23, 1.5, 3, 0.1, -1), (101.9, 96.3))
        with self.assertRaises(ValueError):
            execution.protective_prices(1, 2, 2, 3, 0.1, 1)

    def test_only_normal_post_only_rejection_is_recoverable(self):
        self.assertTrue(execution.benign_entry_rejection("POST_ONLY order would be a taker"))
        self.assertFalse(execution.benign_entry_rejection("insufficient margin"))


class ConfigValidationTests(unittest.TestCase):
    def test_malformed_parameters_fail_at_construction(self):
        bad = [
            dict(trend_sma=201), dict(trend_sma=-1), dict(max_hold=1.5),
            dict(family="unknown"), dict(signal_parameters={"n": 0}),
            dict(signal_parameters={"n": 300}), dict(family="cmo", signal_parameters={"n": 200, "s": 100}),
            dict(family="dual_thrust", signal_parameters={"n": 4, "k": float("nan")}),
        ]
        for changes in bad:
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    execution.BaseStrategy(ten_config(**changes))


class AccountingTests(unittest.TestCase):
    def test_foreign_fill_does_not_touch_sleeve(self):
        sleeve = execution.Sleeve("BTC", None, None, 1000, 1000)
        host = NS(
            sleeves={"BTC": sleeve}, order_sleeves={}, audit={"fees": 0.0, "fills": 0},
            _flatten=lambda s: None, _fail=lambda s, r: None,
        )
        event = NS(
            instrument_id="BTC", client_order_id="foreign", last_qty=2, last_px=100,
            commission=1, order_side=OrderSide.BUY,
        )
        execution.BaseStrategy.on_order_filled(host, event)
        self.assertEqual((sleeve.cash, sleeve.signed_qty), (1000, 0))

    def test_reentrant_flatten_submits_only_one_reduce_only_close(self):
        sleeve = execution.Sleeve("BTC", None, None, 1000, 1000)
        sent = []
        position = NS(is_long=True, quantity=1)
        host = NS(
            _active=lambda oid: None, _positions=lambda s: [position], _orders=lambda s: [],
            order_factory=NS(market=lambda **kw: NS(client_order_id="close", **kw)),
        )
        entered = [False]

        def cancel(s, oid):
            if not entered[0]:
                entered[0] = True
                execution.BaseStrategy._flatten(host, s)

        host._cancel = cancel
        host._send = lambda s, order: sent.append(order)
        execution.BaseStrategy._flatten(host, sleeve)
        self.assertEqual(len(sent), 1)
        self.assertTrue(sent[0].reduce_only)
        self.assertEqual(sent[0].quantity, 1)

    def test_open_position_exit_does_not_size_a_new_order(self):
        sleeve = execution.Sleeve("BTC", None, None, 10000, 10000)
        sleeve.instrument = NS()
        sleeve.stream = NS(update=lambda row: ((False, True, False, False), 1.0))
        sleeve.last_ns = 1
        calls = []
        host = NS(
            config=NS(bar_minutes=60, trading_end_ns=0, trading_start_ns=0, max_hold=48),
            sleeves={"BTC": sleeve}, _positions=lambda s: [NS(is_long=True, quantity=2)],
            _orders=lambda s: [], _active=lambda oid: None,
            _flatten=lambda s: calls.append("flatten"), _fail=lambda s, reason: calls.append(reason),
        )
        bar = NS(
            bar_type=NS(instrument_id="BTC"), ts_event=3_600_000_000_000,
            open=10, high=11, low=9, close=10, volume=1,
        )
        sleeve.bar_type = bar.bar_type
        with patch.object(execution, "capital_fraction_decision", side_effect=AssertionError("sized while open")):
            execution.BaseStrategy._bar(host, sleeve, bar)
        self.assertEqual(calls, ["flatten"])


class OpeningTests(unittest.TestCase):
    def host(self, sleeve, min_quantity=None):
        sleeve.instrument = NS(
            price_increment=0.1, multiplier=1, min_quantity=min_quantity, min_notional=None, max_quantity=None,
            make_qty=lambda raw, round_down=True: raw, make_price=lambda value: value,
        )
        sleeve.stream = NS(update=lambda row: ((True, False, False, False), 2.0))
        bar_type = NS(instrument_id=sleeve.instrument_id)
        sleeve.bar_type = bar_type
        sent = []
        host = NS(
            config=ten_config(execution_mode="market"),
            sleeves={sleeve.instrument_id: sleeve}, portfolio=object(), cache=object(),
            _positions=lambda s: [], _orders=lambda s: [], _active=lambda oid: None,
            order_factory=NS(market=lambda **kw: NS(client_order_id="entry", **kw)),
            _send=lambda s, order: sent.append(order),
            audit={"entry_submissions": 0, "max_entry_notional": 0.0},
        )
        host._open = types.MethodType(execution.BaseStrategy._open, host)
        return host, sent, bar_type

    def test_flat_bar_submits_one_sized_order(self):
        sleeve = execution.Sleeve(InstrumentId.from_str("BTCUSDT-PERP.BINANCE"), None, None, 10000, 10000)
        host, sent, bar_type = self.host(sleeve)
        snapshot = NS(current_equity=100000, current_gross_exposure=0, reserved_open_order_exposure=0)
        bar = NS(bar_type=bar_type, ts_event=3_600_000_000_000, open=100, high=101, low=99, close=100, volume=5)
        with patch.object(execution, "account_exposure_snapshot", return_value=snapshot):
            execution.BaseStrategy._bar(host, sleeve, bar)
        self.assertEqual(len(sent), 1)
        self.assertAlmostEqual(float(sent[0].quantity), 95)
        self.assertEqual(sleeve.sizing_block, 0)

    def test_minimum_rejection_does_not_retry_the_same_signal(self):
        sleeve = execution.Sleeve(InstrumentId.from_str("BTCUSDT-PERP.BINANCE"), None, None, 10000, 10000)
        host, sent, bar_type = self.host(sleeve, min_quantity=1000)
        snapshot = NS(current_equity=100000, current_gross_exposure=0, reserved_open_order_exposure=0)
        with patch.object(execution, "account_exposure_snapshot", return_value=snapshot):
            execution.BaseStrategy._bar(host, sleeve, NS(
                bar_type=bar_type, ts_event=3_600_000_000_000, open=100, high=101, low=99, close=100, volume=5,
            ))
            execution.BaseStrategy._bar(host, sleeve, NS(
                bar_type=bar_type, ts_event=7_200_000_000_000, open=100, high=101, low=99, close=100, volume=5,
            ))
        self.assertEqual(sent, [])
        self.assertEqual(sleeve.sizing_block, 1)


class SignalTests(unittest.TestCase):
    def test_streaming_module_exposes_compute(self):
        self.assertTrue(callable(signals.compute))
        self.assertTrue(callable(signals.StreamingSignals))


if __name__ == "__main__":
    unittest.main()
