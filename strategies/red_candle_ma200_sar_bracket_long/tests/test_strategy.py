import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.red_candle_ma200_sar_bracket_long import (
    RedCandleMa200SarBracketLong,
    RedCandleMa200SarBracketLongConfig,
)


def _bar(bar_type: BarType, o: float, h: float, l: float, c: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{o:.2f}"),
        high=Price.from_str(f"{h:.2f}"),
        low=Price.from_str(f"{l:.2f}"),
        close=Price.from_str(f"{c:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = RedCandleMa200SarBracketLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ma_length=20,
            red_candles_min=3,
            red_candles_max=6,
            exit_sma_length=5,
        )
        self.strategy = RedCandleMa200SarBracketLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.stop_loss_pct, 0.005)

    def test_advance_numeric_path(self) -> None:
        close = 60000.0
        for index in range(40):
            is_red = index % 4 != 0
            open_ = close + (50.0 if is_red else -50.0)
            close = open_ - 30.0 if is_red else open_ + 80.0
            bar = _bar(self.bar_type, open_, close + 100.0, close - 100.0, close, index)
            result = self.strategy._advance(bar, trade=False)
            if index >= 25:
                self.assertIsNotNone(result)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.red_candle_ma200_sar_bracket_long import strategy as _module
from strategies.red_candle_ma200_sar_bracket_long.strategy import RedCandleMa200SarBracketLong as _Strategy
from strategies.red_candle_ma200_sar_bracket_long.strategy import RedCandleMa200SarBracketLongConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "red-candle-ma200-sar-bracket-long"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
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


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'stop_loss_pct': 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, restart rebuild and latch ------------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTR = "BTCUSDT-PERP.BINANCE"


def _mbar(high, low, close):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close))


def _stub(*, long=False, positions=None, pending=False, state=None):
    calls = []
    live = {"long": long, "pending": pending,
            "positions": positions if positions is not None else ([_NS(avg_px_open=100.0)] if long else [])}
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(),
        config=_NS(instrument_id=_INSTR, stop_loss_pct=0.005, take_profit_pct=0.005),
        portfolio=_NS(is_net_long=lambda i: live["long"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _stop_price=0.0, _take_profit_price=0.0,
        _advance=lambda bar, trade: state if trade else None,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_rebuild_levels", "_latch_exit"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def test_entry_sets_levels_from_entry_close():
    stub, calls, _ = _stub(state={"entry": True, "exit": False})
    _Strategy.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == [("enter", _Side.BUY, 100.0)]
    assert stub._stop_price == pytest.approx(99.5) and stub._take_profit_price == pytest.approx(100.5)


def test_stop_hit_latches_reduce_only_close_without_entry():
    stub, calls, live = _stub(long=True, state={"entry": True, "exit": False})
    stub._stop_price, stub._take_profit_price = 99.5, 100.5
    _Strategy.on_bar(stub, _mbar(100.2, 99.5, 99.8))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(long=False, positions=[], pending=True)
    _Strategy.on_bar(stub, _mbar(100.2, 99.9, 100.0))
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar(100.2, 99.9, 100.0))
    assert not stub._exit_pending and calls[-1][0] == "enter"


def test_restart_rebuilds_levels_from_avg_px_open():
    stub, calls, _ = _stub(long=True, positions=[_NS(avg_px_open=200.0)], state={"entry": False, "exit": False})
    _Strategy.on_bar(stub, _mbar(200.5, 199.2, 200.0))
    assert calls == [] and stub._stop_price == pytest.approx(199.0)
    _Strategy.on_bar(stub, _mbar(200.5, 199.0, 200.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, positions=[], state={"entry": False, "exit": False})
    _Strategy.on_bar(stub, _mbar(101.0, 99.9, 100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_signal_exit_closes_reduce_only():
    stub, calls, _ = _stub(long=True, state={"entry": False, "exit": True})
    stub._stop_price, stub._take_profit_price = 90.0, 110.0
    _Strategy.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == [("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, state={"entry": True, "exit": False})
    _Strategy.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
