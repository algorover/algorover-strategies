import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.mtf_cci_macd_ut_bot_bracket_long import (
    MtfCciMacdUtBotBracketLong,
    MtfCciMacdUtBotBracketLongConfig,
)


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = MtfCciMacdUtBotBracketLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
        )
        self.strategy = MtfCciMacdUtBotBracketLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.cci_period, 20)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(40):
            close += 25.0
            bar = Bar(
                bar_type=self.bar_type,
                open=Price.from_str(f"{close - 10:.1f}"),
                high=Price.from_str(f"{close + 30:.1f}"),
                low=Price.from_str(f"{close - 30:.1f}"),
                close=Price.from_str(f"{close:.1f}"),
                volume=Quantity.from_str("12"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            long_sig, short_sig = self.strategy._advance(bar, trade=False)
            self.assertFalse(long_sig)
            self.assertFalse(short_sig)


if __name__ == "__main__":
    unittest.main()


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _Side
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.mtf_cci_macd_ut_bot_bracket_long import strategy as _module

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MtfCciMacdUtBotBracketLong
_CFG = _module.MtfCciMacdUtBotBracketLongConfig
_SLUG = "mtf-cci-macd-ut-bot-bracket-long"
_INSTRUMENT = "ETHUSDT-PERP.BINANCE"


def _preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _CFG(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _CLS._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0, max_total_exposure_fraction=1.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0, max_total_exposure_fraction=1.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


@_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _CLS(_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _price(value):
    return _NS(as_double=lambda: value)


def _market_bar(high, low, close, open_=None):
    return _NS(high=_price(high), low=_price(low), close=_price(close),
               open=_price(close if open_ is None else open_))


# --- percent bracket exits, latch and restart -----------------------------------------


@_pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5},
                                        {"stop_loss_pct": 0.00001}, {"stop_loss_pct": 1.0}])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, sig=(False, False)):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, signal_bar_type="BT", instrument=object(),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _stop_price=0.0, _take_profit_price=0.0, _entry_price=0.0,
    )
    stub.sig = sig
    stub._advance = lambda bar, trade: stub.sig
    stub._enter = lambda side, price: calls.append(("enter", side))
    for name in ("on_bar", "_bracket_hit", "_arm_brackets", "_clear_brackets", "_latch_exit", "_has_pending"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def _xbar(high=100.2, low=99.8, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close))


def test_v3_flat_signal_enters_with_percent_bracket():
    stub, calls, _ = _stub(sig=(True, False))
    stub.on_bar(_xbar())
    assert calls == [("enter", _Side.BUY)]
    assert stub._stop_price == _pytest.approx(99.5) and stub._take_profit_price == _pytest.approx(100.5)


def test_v3_stop_latches_reduce_only_close_until_flat():
    stub, calls, state = _stub(long=True)
    stub._stop_price, stub._take_profit_price = 99.5, 100.5
    stub.on_bar(_xbar(low=99.51))
    assert calls == []
    stub.on_bar(_xbar(low=99.5))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    stub.sig = (True, False)
    stub.on_bar(_xbar())
    assert stub._exit_pending and ("enter", _Side.BUY) not in calls
    state["pending"] = False
    stub.on_bar(_xbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_v3_restart_rebuilds_bracket_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    stub.on_bar(_xbar(low=199.1, high=200.5, close=199.5))
    assert calls == [] and stub._stop_price == _pytest.approx(199.0)
    stub.on_bar(_xbar(low=199.0, high=200.5, close=199.5))
    assert calls == [("cancel",), ("close", True)]


def test_v3_short_restart_rebuilds_short_bracket():
    stub, calls, _ = _stub(short=True, avg=100.0)
    stub.on_bar(_xbar(high=100.49, low=99.9))
    assert calls == [] and stub._stop_price == _pytest.approx(100.5)
    stub.on_bar(_xbar(high=100.5, low=99.9))
    assert calls == [("cancel",), ("close", True)]


def test_v3_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    stub.on_bar(_xbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_v3_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, sig=(True, False))
    stub.on_bar(_xbar())
    assert calls == []
