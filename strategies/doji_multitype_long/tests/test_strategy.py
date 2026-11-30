import ast
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.doji_multitype_long import DojiMultitypeLong, DojiMultitypeLongConfig
from strategies.doji_multitype_long import strategy as module
from strategies.doji_multitype_long.strategy import _doji_buy_signal, _stop_hit

PACKAGE = Path(__file__).resolve().parents[1]
PRESET = json.loads((PACKAGE / "configs" / "default.json").read_text())["strategy"]

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")


def _bar(open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DojiMultitypeLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = DojiMultitypeLong(config)
        self.assertEqual(strategy.config.doji_body_pct, 0.0005)

    def test_doji_signal_detects_long_shadows(self):
        close = 50000.0
        open_ = 50000.0
        self.assertTrue(
            _doji_buy_signal(
                open_,
                50100.0,
                49900.0,
                close,
                doji_body_pct=0.0005,
                long_legged_body_pct=0.0002,
            )
        )

    def test_advance_synthetic_bars(self):
        config = DojiMultitypeLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = DojiMultitypeLong(config)
        for i in range(10):
            strategy._advance(_bar(50000.0, 50100.0, 49900.0, 50000.0, i + 1), trade=False)
        result = strategy._advance(_bar(50000.0, 50120.0, 49880.0, 50000.0, 11), trade=True)
        self.assertIsNotNone(result)


def _sizing_strategy(**overrides):
    cfg = dict(PRESET)
    cfg.update(overrides)
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(
            multiplier=2.0, min_quantity=0.01, min_notional=1.0,
            make_qty=lambda raw, round_down: int(raw * 100) / 100,
        ),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or strategy.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = DojiMultitypeLong._qty(strategy, 100.0)
    reader.assert_called_once_with(
        strategy.portfolio, strategy.cache, [strategy.config.instrument_id], fallback_price=100.0,
    )
    return result


def _event(output: str) -> dict:
    lines = [line for line in output.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1, output
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


class ManagedSizingTests(unittest.TestCase):
    def _capture(self, **kwargs):
        from io import StringIO
        from contextlib import redirect_stdout
        buffer = StringIO()
        with redirect_stdout(buffer):
            result = _size(**kwargs)
        return result, _event(buffer.getvalue())

    def test_preset_maps_old_notional_fraction(self):
        self.assertNotIn("notional_fraction", PRESET)
        self.assertEqual(PRESET["leverage"] * PRESET["order_fraction"], 0.3)
        self.assertLessEqual(PRESET["order_fraction"], PRESET["max_total_exposure_fraction"])
        config = DojiMultitypeLongConfig(**{
            **PRESET,
            "instrument_id": InstrumentId.from_str(PRESET["instrument_id"]),
            "bar_type": BarType.from_str(PRESET["bar_type"]),
        })
        DojiMultitypeLong(config)

    def test_approval_linear_in_leverage_with_contract_multiplier(self):
        for leverage in (1.0, 2.0):
            quantity, event = self._capture(strategy=_sizing_strategy(
                leverage=leverage, max_equivalent_leverage=5.0,
            ))
            expected = PRESET["initial_capital"] * leverage * PRESET["order_fraction"] / 200.0
            self.assertAlmostEqual(float(quantity), expected)
            self.assertEqual(event["event"], "order_sizing.approved")
            self.assertEqual(event["strategy_slug"], "doji-multitype-long")
            self.assertAlmostEqual(event["context"]["actual_notional"], expected * 200.0)

    def _assert_exposure_rejected(self, **kwargs):
        quantity, event = self._capture(strategy=_sizing_strategy(), **kwargs)
        self.assertIsNone(quantity)
        self.assertEqual(event["event"], "order_sizing.rejected")
        self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")
        self.assertEqual(event["error"]["effect"], "known_no_effect")
        self.assertIs(event["error"]["retry_safe"], False)
        self.assertEqual(event["error"]["recovery"], "correct_input")

    def test_rejects_with_existing_position(self):
        self._assert_exposure_rejected(gross=PRESET["initial_capital"] * PRESET["max_equivalent_leverage"])

    def test_rejects_with_reserved_opening_order(self):
        self._assert_exposure_rejected(reserved=PRESET["initial_capital"] * PRESET["max_equivalent_leverage"])

    def test_rejects_after_equity_loss(self):
        # Filled exposure still counts against the cap after equity falls.
        self._assert_exposure_rejected(equity=PRESET["initial_capital"] / 2,
                                       gross=PRESET["initial_capital"] * PRESET["max_equivalent_leverage"] / 2)

    def test_every_sizing_call_passes_explicit_snapshot(self):
        tree = ast.parse((PACKAGE / "strategy.py").read_text())
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id == "capital_fraction_decision"]
        self.assertEqual(len(calls), 1)
        for call in calls:
            self.assertLessEqual(
                {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                 "max_equivalent_leverage"},
                {keyword.arg for keyword in call.keywords},
            )

    def test_invalid_config_rejected(self):
        base = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BAR_TYPE,
        }
        with self.assertRaises(ValueError):
            DojiMultitypeLong(DojiMultitypeLongConfig(**base, order_fraction=0.5))
        with self.assertRaises(ValueError):
            DojiMultitypeLong(DojiMultitypeLongConfig(**base, stop_loss_pct=100.0))
        with self.assertRaises(ValueError):
            DojiMultitypeLong(DojiMultitypeLongConfig(**base, stop_loss_pct=0.0001))


def _latch_strategy(state):
    return SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST", stop_loss_pct=10.0),
        signal_bar_type="BAR", instrument=object(), _exit_pending=False,
        portfolio=SimpleNamespace(is_net_long=lambda ident: state["long"]),
        _advance=Mock(return_value=True), _has_pending=lambda: state["pending"],
        _average_entry=lambda: 100.0 if state["long"] else None,
        cancel_all_orders=Mock(), close_all_positions=Mock(), _enter=Mock(),
    )


class RiskExitTests(unittest.TestCase):
    def _bar(self, low):
        return SimpleNamespace(bar_type="BAR", low=SimpleNamespace(as_double=lambda: low),
                               close=SimpleNamespace(as_double=lambda: 100.0))

    def _bind(self, strategy):
        for name in ("_stop_required", "_run_exit_latch"):
            setattr(strategy, name, getattr(DojiMultitypeLong, name).__get__(strategy))

    def test_stop_threshold_uses_average_fill(self):
        self.assertTrue(_stop_hit(90.0, 100.0, 10.0))
        self.assertFalse(_stop_hit(90.01, 100.0, 10.0))

    def test_stop_latches_reduce_only_close_until_flat(self):
        state = {"long": True, "pending": False}
        strategy = _latch_strategy(state)
        self._bind(strategy)
        DojiMultitypeLong.on_bar(strategy, self._bar(89.0))
        self.assertTrue(strategy._exit_pending)
        strategy.close_all_positions.assert_called_once_with("TEST", reduce_only=True)
        strategy._enter.assert_not_called()
        state["pending"] = True
        DojiMultitypeLong.on_bar(strategy, self._bar(101.0))
        strategy.cancel_all_orders.assert_called_once_with("TEST")
        self.assertEqual(strategy.close_all_positions.call_count, 1)
        state["pending"] = False
        DojiMultitypeLong.on_bar(strategy, self._bar(101.0))
        self.assertEqual(strategy.close_all_positions.call_count, 2)  # latched after recovery
        state["long"] = False
        DojiMultitypeLong.on_bar(strategy, self._bar(101.0))
        self.assertFalse(strategy._exit_pending)
        strategy._enter.assert_not_called()  # the unlatch bar never opens
        DojiMultitypeLong.on_bar(strategy, self._bar(101.0))
        strategy._enter.assert_called_once_with(module.OrderSide.BUY, 100.0)

    def test_no_stop_above_threshold_and_no_entry_while_long(self):
        state = {"long": True, "pending": False}
        strategy = _latch_strategy(state)
        self._bind(strategy)
        DojiMultitypeLong.on_bar(strategy, self._bar(95.0))
        strategy.close_all_positions.assert_not_called()
        strategy._enter.assert_not_called()


if __name__ == "__main__":
    unittest.main()
