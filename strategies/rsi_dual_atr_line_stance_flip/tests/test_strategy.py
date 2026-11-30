import math
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.rsi_dual_atr_line_stance_flip import (
    RsiDualAtrLineStanceFlip,
    RsiDualAtrLineStanceFlipConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    spread = 120.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 5:.1f}"),
        high=Price.from_str(f"{close + spread:.1f}"),
        low=Price.from_str(f"{close - spread:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str("120.5"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = RsiDualAtrLineStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.rsi_length_1, 14)

    def test_indicator_path_warms(self) -> None:
        config = RsiDualAtrLineStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            rsi_length_1=5,
            rsi_length_2=8,
            atr_length=5,
        )
        strategy = RsiDualAtrLineStanceFlip(config)
        for i in range(30):
            close = 50000.0 + math.sin(i / 2.0) * 600.0
            state = strategy._advance(_bar(close, i + 1), trade=True)
            if state is not None:
                self.assertIn("rsi_long", state)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.rsi_dual_atr_line_stance_flip import strategy as strategy_module
from strategies.rsi_dual_atr_line_stance_flip.strategy import RsiDualAtrLineStanceFlip, RsiDualAtrLineStanceFlipConfig

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "rsi-dual-atr-line-stance-flip"


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = RsiDualAtrLineStanceFlip._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
            "max_equivalent_leverage"} <= {k.arg for k in calls[0].keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return RsiDualAtrLineStanceFlipConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RsiDualAtrLineStanceFlip(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


INSTRUMENT = "ETHUSDT-PERP.BINANCE"
BAR = _BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
Strategy_ = RsiDualAtrLineStanceFlip


def _state(*, rsi_long=False, atr_long=False, rsi_short=False, atr_short=False):
    return {"rsi_long": rsi_long, "rsi_short": rsi_short, "atr_long": atr_long,
            "atr_short": atr_short}


LONG = _state(rsi_long=True, atr_long=True)
SHORT = _state(rsi_short=True, atr_short=True)


def _bar_stub(*, long=False, short=False, pending=False, state=None, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    live = {"positions": positions if open_positions is None else open_positions,
            "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=8.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar, trade: state if state is not None else _state(),
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(Strategy_, name), stub))
    return stub, calls, live


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_opposite_stance_closes_first_and_opens_only_after_position_closed():
    stub, calls, live = _bar_stub(long=True, state=SHORT)
    Strategy_.on_bar(stub, _market_bar(102.0, 98.0, 99.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 99.0)
    live["positions"] = []
    Strategy_.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, 99.0)


def test_single_leg_failure_closes_without_entry():
    stub, calls, live = _bar_stub(long=True, state=_state(rsi_short=True, atr_long=True))
    Strategy_.on_bar(stub, _market_bar(102.0, 98.0, 99.0))
    assert calls == [("close", INSTRUMENT, True)] and stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, state=LONG)
    Strategy_.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    Strategy_.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, live2 = _bar_stub(short=True, state=LONG)
    Strategy_.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    live2["positions"], live2["pending"] = [], True
    Strategy_.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_stop_loss_cancels_and_closes_reduce_only_without_flip():
    stub, calls, _ = _bar_stub(long=True, state=SHORT, avg_px_open=100.0)
    Strategy_.on_bar(stub, _market_bar(101.0, 92.0, 93.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_restart_short_stop_is_rebuilt_from_average_entry():
    # No per-entry state is stored: after a restart the stop derives from avg_px_open.
    stub, calls, _ = _bar_stub(short=True, state=SHORT, avg_px_open=100.0)
    Strategy_.on_bar(stub, _market_bar(107.99, 99.0, 105.0))
    assert calls == []
    Strategy_.on_bar(stub, _market_bar(108.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, live = _bar_stub(pending=True, state=LONG)
    stub._exit_pending = True
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_stance_does_not_add():
    stub, calls, _ = _bar_stub(long=True, state=LONG)
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"max_total_exposure_fraction": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Strategy_(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
