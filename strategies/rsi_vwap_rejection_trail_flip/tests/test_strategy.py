import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.rsi_vwap_rejection_trail_flip import (
    RsiVwapRejectionTrailFlip,
    RsiVwapRejectionTrailFlipConfig,
)


def _bar(
    bar_type: BarType,
    high: float,
    low: float,
    close: float,
    ts: int,
    volume: float = 1000.0,
) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.4f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = RsiVwapRejectionTrailFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            rsi_length=5,
            atr_length=5,
            min_volume=100.0,
            cooldown_bars=1,
        )
        self.strategy = RsiVwapRejectionTrailFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertTrue(self.config.use_trailing)

    def test_advance_numeric_path(self) -> None:
        close = 3000.0
        base_ts = 1_700_000_000_000_000_000
        for index in range(30):
            close += 10.0 if index % 2 else -8.0
            bar = _bar(
                self.bar_type,
                high=close + 15.0,
                low=close - 15.0,
                close=close,
                ts=base_ts + index * 3_600_000_000_000,
            )
            result = self.strategy._advance(bar, trade=False)
            if index >= 20:
                self.assertIsNotNone(result)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide as _OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy  # noqa: E402
from strategies.rsi_vwap_rejection_trail_flip import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.RsiVwapRejectionTrailFlip
_CFG = _module.RsiVwapRejectionTrailFlipConfig
_SLUG = "rsi-vwap-rejection-trail-flip"
_SIZER = "_qty"
_LEGACY_NOTIONAL = 0.3
_STOP_PARAMS = []
_INVALID = [{'order_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}, {'leverage': 0.5}, {'trailing_pct': 0.05}, {'trailing_pct': 100.0}]


def _preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    for key, value in list(cfg.items()):
        if key == "instrument_id":
            cfg[key] = _InstrumentId.from_str(value)
        elif key.endswith("bar_type"):
            cfg[key] = _BarType.from_str(value)
    return _CFG(**cfg)


_IID = _config().instrument_id
_BAR = _config().bar_type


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
        result = getattr(_CLS, _SIZER)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    capital = max(cfg["initial_capital"], 1000.0 / cfg["order_fraction"])
    one = _size(_sizing_stub(initial_capital=capital, leverage=1.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=capital, leverage=2.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    _event(capsys)
    expected = capital * cfg["order_fraction"] / (100.0 * 2.0)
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
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(_LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in _STOP_PARAMS:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@_pytest.mark.parametrize("overrides", _INVALID)
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))


def test_v3_package_discovery_resolves_strategy():
    descriptor = _resolve_strategy("rsi_vwap_rejection_trail_flip", strategies_root=_Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is _CLS
    assert descriptor.config_cls is _CFG


def _value(v):
    return _NS(as_double=lambda: v)


def _market_bar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts_event=0, bar_type=None):
    return _NS(bar_type=bar_type or _BAR, high=_value(high), low=_value(low), close=_value(close),
               open=_value(close if open_ is None else open_), volume=_value(volume),
               ts_event=ts_event, ts_init=ts_event)


def _orders(calls):
    return [c for c in calls if c[0] in ("enter", "close", "cancel", "reduce")]


def _stub(*, side=0, pending=False, avg=100.0, record=True, signal=None, **overrides):
    calls = []
    st = {"side": side, "pending": pending, "signal": signal}
    stub = _NS(
        id="S-1", instrument=object(), config=_config(**overrides), signal_bar_type=_BAR,
        portfolio=_NS(is_net_long=lambda i: st["side"] == 1, is_net_short=lambda i: st["side"] == -1),
        cache=_NS(orders_open=lambda **kw: [1] if st["pending"] else [],
                  orders_inflight=lambda **kw: [],
                  positions_open=lambda **kw: ([_NS(avg_px_open=avg)] if st["side"] and record else [])),
        _exit_pending=False, _pending_entry_side=None, _pending_entry_price=0.0,
        _trail_stop=0.0, _trail_offset=0.0, _trail_peak=0.0, _trail_floor=0.0,
        _stop_price=0.0, _take_profit_price=0.0, _atr=_NS(value=2.0),
        _bar_index=50, _last_long_bar=-10_000, _last_short_bar=-10_000,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_side", "_exit_hit", "_latch_exit", "_reverse_to", "_has_pending", "_clear_exits",
                 "_arm_exits", "_bracket_hit"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub._advance = lambda bar, trade: st["signal"]
    stub._enter = lambda side, price: calls.append(("enter", side, price))
    return stub, calls, st


def test_v3_flat_signal_opens_through_sizing_path():
    stub, calls, _ = _stub(signal=(True, False))
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("enter", _OrderSide.BUY, 100.0)] and stub._last_long_bar == 50


def test_v3_entry_arms_source_trailing_exit_from_signal_close():
    stub, _, _ = _stub()
    stub._qty = lambda price: None
    _CLS._enter(stub, _OrderSide.SELL, 200.0)
    assert stub._trail_floor == 200.0 and stub._trail_offset == _pytest.approx(3.0)


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, st = _stub(side=-1, signal=(True, False))
    stub._trail_floor, stub._trail_offset = 99.0, 5.0
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("close", _IID, True)] and stub._pending_entry_side == _OrderSide.BUY
    _CLS.on_position_closed(stub, None)
    assert not [c for c in calls if c[0] == "enter"]
    st["side"], st["pending"] = 0, True
    _CLS.on_position_closed(stub, None)
    assert not [c for c in calls if c[0] == "enter"]
    st["pending"] = False
    _CLS.on_position_closed(stub, None)
    assert _orders(calls)[-1] == ("enter", _OrderSide.BUY, 100.0) and stub._pending_entry_side is None


def test_v3_no_second_entry_while_pending():
    stub, calls, _ = _stub(pending=True, signal=(True, False))
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == []


def test_v3_trailing_stop_latches_reduce_only_close_without_entry():
    stub, calls, _ = _stub(side=1, signal=(False, True))
    stub._trail_peak, stub._trail_offset = 100.0, 1.5
    stub._pending_entry_side = None
    _CLS.on_bar(stub, _market_bar(high=101.0, low=99.51, close=100.0))
    assert ("cancel", _IID) not in calls
    stub, calls, _ = _stub(side=1, signal=(False, True))
    stub._trail_peak, stub._trail_offset = 100.0, 1.5
    _CLS.on_bar(stub, _market_bar(high=101.0, low=99.5, close=100.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    assert stub._exit_pending is True and stub._pending_entry_side is None


def test_v3_restart_exit_rebuilt_from_average_fill_or_closed():
    stub, calls, _ = _stub(side=-1, avg=200.0)
    _CLS.on_bar(stub, _market_bar(high=202.99, low=200.0, close=201.0))
    assert _orders(calls) == [] and stub._trail_offset == _pytest.approx(3.0)
    _CLS.on_bar(stub, _market_bar(high=202.5, low=199.5, close=201.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    stub, calls, _ = _stub(side=1, record=False)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    stub, calls, _ = _stub(side=1, avg=100.0, use_trailing=False)
    _CLS.on_bar(stub, _market_bar(high=102.0, low=97.01, close=100.0))
    assert _orders(calls) == [] and stub._stop_price == _pytest.approx(97.0)
    _CLS.on_bar(stub, _market_bar(high=101.0, low=97.0, close=100.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, st = _stub(pending=True, signal=(True, False))
    stub._exit_pending = True
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    st["pending"] = False
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is False and not [c for c in calls if c[0] == "enter"]
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls)[-1] == ("enter", _OrderSide.BUY, 100.0)


if __name__ == "__main__":
    unittest.main()
