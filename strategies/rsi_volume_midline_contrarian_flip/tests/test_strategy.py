import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.rsi_volume_midline_contrarian_flip import (
    RsiVolumeMidlineContrarianFlip,
    RsiVolumeMidlineContrarianFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = RsiVolumeMidlineContrarianFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = RsiVolumeMidlineContrarianFlip(config)
        self.assertEqual(strategy.config.oversold, 30)

    def test_advance_numeric_path(self) -> None:
        config = RsiVolumeMidlineContrarianFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            rsi_period=5,
            volume_ma_period=3,
        )
        strategy = RsiVolumeMidlineContrarianFlip(config)
        bar_type = config.bar_type
        close = 100.0
        for index in range(30):
            close += -0.8 if index % 2 == 0 else 0.3
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.2:.2f}"),
                high=Price.from_str(f"{close + 0.4:.2f}"),
                low=Price.from_str(f"{close - 0.4:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str(str(100 + index * 5)),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            result = strategy._advance(bar, trade=False)
            if index > 8:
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
from strategies.rsi_volume_midline_contrarian_flip import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.RsiVolumeMidlineContrarianFlip
_CFG = _module.RsiVolumeMidlineContrarianFlipConfig
_SLUG = "rsi-volume-midline-contrarian-flip"
_SIZER = "_qty"
_LEGACY_NOTIONAL = 0.3
_STOP_PARAMS = ['stop_loss_pct']
_INVALID = [{'order_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}, {'leverage': 0.5}, {'stop_loss_pct': 0.05}, {'stop_loss_pct': 100.0}]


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
    descriptor = _resolve_strategy("rsi_volume_midline_contrarian_flip", strategies_root=_Path(__file__).resolve().parents[2])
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


def _stub(*, side=0, pending=False, avg=100.0, record=True, signal=(False, False, False, False)):
    calls = []
    st = {"side": side, "pending": pending, "signal": signal}
    stub = _NS(
        id="S-1", instrument=object(), config=_config(), signal_bar_type=_BAR,
        portfolio=_NS(is_net_long=lambda i: st["side"] == 1, is_net_short=lambda i: st["side"] == -1),
        cache=_NS(orders_open=lambda **kw: [1] if st["pending"] else [],
                  orders_inflight=lambda **kw: [],
                  positions_open=lambda **kw: ([_NS(avg_px_open=avg)] if st["side"] and record else [])),
        _exit_pending=False, _pending_entry_side=None, _pending_entry_price=0.0,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ('_side', '_stop_hit', '_latch_exit', '_reverse_to', '_has_pending'):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub._advance = lambda bar, trade: st["signal"]
    stub._enter = lambda side, price: calls.append(("enter", side, price))
    return stub, calls, st


def test_v3_flat_signal_opens_through_sizing_path():
    stub, calls, _ = _stub(signal=(True, False, False, False))
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("enter", _OrderSide.BUY, 100.0)]
    stub, calls, _ = _stub(signal=(False, True, False, False))
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("enter", _OrderSide.SELL, 100.0)]


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, st = _stub(side=-1, signal=(True, False, False, False))
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("close", _IID, True)] and stub._pending_entry_side == _OrderSide.BUY
    st["signal"] = (False, False, False, False)
    _CLS.on_position_closed(stub, None)  # still short: nothing opens
    assert not [c for c in calls if c[0] == "enter"]
    st["side"], st["pending"] = 0, True
    _CLS.on_position_closed(stub, None)  # flat but an order is pending
    assert not [c for c in calls if c[0] == "enter"]
    st["pending"] = False
    _CLS.on_position_closed(stub, None)
    assert _orders(calls)[-1] == ("enter", _OrderSide.BUY, 100.0) and stub._pending_entry_side is None


def test_v3_no_second_entry_while_pending():
    stub, calls, _ = _stub(pending=True, signal=(True, False, False, False))
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == []


def test_v3_percent_stop_boundaries_use_actual_average_fill():
    stub, calls, _ = _stub(side=1, avg=100.0)
    _CLS.on_bar(stub, _market_bar(low=100.0 * (100.0 - 10.0) / 100.0 + 0.01))
    assert _orders(calls) == []
    _CLS.on_bar(stub, _market_bar(low=100.0 * (100.0 - 10.0) / 100.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    assert stub._exit_pending is True
    stub, calls, _ = _stub(side=-1, avg=100.0, signal=(True, False, False, False))
    _CLS.on_bar(stub, _market_bar(high=100.0 * (100.0 + 10.0) / 100.0 - 0.01))
    assert ("cancel", _IID) not in calls
    stub, calls, _ = _stub(side=-1, avg=100.0, signal=(True, False, False, False))
    _CLS.on_bar(stub, _market_bar(high=100.0 * (100.0 + 10.0) / 100.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    assert stub._pending_entry_side is None


def test_v3_restart_position_stop_rebuilt_or_closed():
    stub, calls, _ = _stub(side=1, avg=200.0)
    _CLS.on_bar(stub, _market_bar(high=201.0, low=200.0 * (100.0 - 10.0) / 100.0, close=190.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    stub, calls, _ = _stub(side=-1, record=False)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, st = _stub(pending=True, signal=(True, False, False, False))
    stub._exit_pending = True
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    st["pending"] = False
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is False and not [c for c in calls if c[0] == "enter"]
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls)[-1] == ("enter", _OrderSide.BUY, 100.0)
    _CLS.on_position_closed(stub, None)
    assert [c for c in calls if c[0] == "enter"] == [("enter", _OrderSide.BUY, 100.0)]


def test_v3_midline_exit_closes_reduce_only_without_reentry():
    stub, calls, _ = _stub(side=1, signal=(False, False, True, False))
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("close", _IID, True)] and stub._pending_entry_side is None


if __name__ == "__main__":
    unittest.main()
