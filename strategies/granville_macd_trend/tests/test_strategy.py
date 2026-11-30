import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.granville_macd_trend import GranvilleMacdTrend
from strategies.granville_macd_trend import GranvilleMacdTrendConfig


def make_bar(bar_type: BarType, close: float, high: float, low: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class GranvilleMacdTrendTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")

    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = GranvilleMacdTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_period=20,
            macd_fast=12,
            macd_slow=26,
            macd_signal=9,
            take_profit_multiplier=1.618,
            order_fraction=0.10,
        )
        self.assertEqual(config.ema_period, 20)
        self.assertEqual(config.macd_fast, 12)
        self.assertEqual(config.macd_slow, 26)
        self.assertEqual(config.macd_signal, 9)
        self.assertEqual(config.take_profit_multiplier, 1.618)
        self.assertEqual(config.order_fraction, 0.10)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = GranvilleMacdTrendConfig(**values)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.macd_slow + config.macd_signal)
        self.assertFalse(payload["backtest"]["download"])

    def test_state_sequence_requires_retest_cross_after_breakout(self) -> None:
        config = GranvilleMacdTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_period=10,
            macd_fast=2,
            macd_slow=4,
            macd_signal=2,
        )
        strategy = GranvilleMacdTrend(config)
        closes = [100 - index for index in range(12)]
        closes.extend([100, 104, 108, 106, 110, 108, 112])
        bars = [(close, close + 1, close - 1) for close in closes]
        entries = [
            strategy._advance(make_bar(self.bar_type, close, high, low, index))
            for index, (close, high, low) in enumerate(bars)
        ]
        self.assertFalse(any(entries[:-1]))
        self.assertTrue(entries[-1])
        self.assertEqual(strategy._entry_stop, 99.0)
        self.assertEqual(strategy._entry_range, 2.0)

    def test_new_reversal_replaces_pending_risk_anchor(self) -> None:
        config = GranvilleMacdTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_period=2,
            macd_fast=2,
            macd_slow=3,
            macd_signal=2,
        )
        strategy = GranvilleMacdTrend(config)
        for index, close in enumerate([10, 8, 12]):
            strategy._advance(make_bar(self.bar_type, close, close + 1, close - 1, index))
        self.assertTrue(strategy._granville_done)
        self.assertEqual(strategy._entry_stop, 11.0)
        strategy._advance(make_bar(self.bar_type, 7, 8, 6, 3))
        strategy._advance(make_bar(self.bar_type, 14, 17, 5, 4))
        self.assertEqual(strategy._entry_stop, 5.0)
        self.assertEqual(strategy._entry_range, 12.0)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _v3_ast
import json as _v3_json
from pathlib import Path as _V3Path
from types import MethodType as _V3MethodType
from types import SimpleNamespace as _V3NS
from unittest.mock import patch as _v3_patch

import pytest as _v3_pytest
from nautilus_trader.model.data import BarType as _V3BarType
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId

from strategies.granville_macd_trend import strategy as _v3_module

_V3_PACKAGE = _V3Path(__file__).resolve().parents[1]
_V3_CLASS = _v3_module.GranvilleMacdTrend
_V3_CONFIG = _v3_module.GranvilleMacdTrendConfig


def _v3_preset() -> dict:
    return _v3_json.loads((_V3_PACKAGE / "configs/default.json").read_text())


def _v3_sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _V3NS(
        config=_V3NS(**cfg), portfolio=object(), cache=object(),
        instrument=_V3NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                         make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _v3_size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _V3NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _v3_patch.object(_v3_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _V3_CLASS._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _v3_event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _v3_json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _v3_size(_v3_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _v3_event(capsys)
    two = _v3_size(_v3_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _v3_event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _v3_pytest.approx(expected, abs=0.01)
    assert float(two) == _v3_pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _v3_json.loads((_V3_PACKAGE / "marketplace.json").read_text())["slug"]


@_v3_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _v3_sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _v3_size(stub, **kwargs) is None
    event = _v3_event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _v3_ast.parse((_V3_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Call)
             and isinstance(n.func, _v3_ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _V3InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _V3BarType.from_str(cfg["bar_type"])
    return _V3_CONFIG(**cfg)


@_v3_pytest.mark.parametrize("overrides", [{"order_fraction": 0.2}, {"max_total_exposure_fraction": 1.5}])
def test_v3_invalid_config_rejected(overrides):
    with _v3_pytest.raises(ValueError):
        _V3_CLASS(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _V3_CLASS(_v3_config())
    manifest = _v3_json.loads((_V3_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _v3_pytest.approx(0.1)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


_V3_INSTRUMENT = "BTCUSDT-PERP.BINANCE"
_V3_BAR = _V3BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _v3_bar_stub(*, long=False, pending=False, entry=False, stop=90.0, target=150.0,
                 open_positions=None):
    calls = []
    state = {"positions": [object()] if long else [] if open_positions is None else open_positions}
    stub = _V3NS(
        id="S-1", instrument=object(), signal_bar_type=_V3_BAR,
        config=_V3NS(instrument_id=_V3_INSTRUMENT, bar_type=_V3_BAR, take_profit_multiplier=1.618),
        portfolio=_V3NS(is_net_long=lambda i: long, is_net_short=lambda i: False),
        cache=_V3NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _stop_price=stop, _take_profit_price=target,
        _entry_stop=95.0, _entry_range=10.0,
        _advance=lambda bar: entry,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda price: calls.append(("enter", price)),
    )
    for name in ("_latch_exit", "_is_flat", "_flatten"):
        setattr(stub, name, _V3MethodType(getattr(_V3_CLASS, name), stub))
    return stub, calls, state


def _v3_market_bar(high, low, close):
    return _V3NS(bar_type=_V3_BAR, high=_V3NS(as_double=lambda: high),
                 low=_V3NS(as_double=lambda: low), close=_V3NS(as_double=lambda: close))


def test_v3_reversal_bar_stop_cancels_closes_and_latches_without_entry():
    stub, calls, _ = _v3_bar_stub(long=True, entry=True, stop=90.0)
    _V3_CLASS.on_bar(stub, _v3_market_bar(101.0, 90.0, 91.0))
    assert calls == [("cancel", _V3_INSTRUMENT), ("close", _V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_stop_not_hit_above_level():
    stub, calls, _ = _v3_bar_stub(long=True, stop=90.0)
    _V3_CLASS.on_bar(stub, _v3_market_bar(101.0, 90.01, 95.0))
    assert calls == [] and stub._exit_pending is False


def test_v3_restart_without_recorded_stop_closes_via_latch():
    # After a restart the in-memory stop is gone; the long is closed rather than left unprotected.
    stub, calls, _ = _v3_bar_stub(long=True, stop=0.0, target=0.0)
    _V3_CLASS.on_bar(stub, _v3_market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", _V3_INSTRUMENT), ("close", _V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _v3_bar_stub(pending=True, entry=True)
    stub._exit_pending = True
    _V3_CLASS.on_bar(stub, _v3_market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _V3_CLASS.on_bar(stub, _v3_market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_v3_take_profit_then_same_bar_entry_is_deferred_until_flat():
    stub, calls, state = _v3_bar_stub(long=True, entry=True, stop=90.0, target=150.0)
    _V3_CLASS.on_bar(stub, _v3_market_bar(150.0, 99.0, 140.0))
    assert calls == [("close", _V3_INSTRUMENT, True)]
    assert stub._deferred_entry == 140.0
    assert stub._stop_price == 95.0
    state["positions"] = []
    _V3_CLASS.on_position_closed(stub, _V3NS(instrument_id=_V3_INSTRUMENT))
    assert calls[-1] == ("enter", 140.0)


def test_v3_flat_entry_goes_through_managed_entry():
    stub, calls, _ = _v3_bar_stub(entry=True)
    _V3_CLASS.on_bar(stub, _v3_market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)]


if __name__ == "__main__":
    unittest.main()
