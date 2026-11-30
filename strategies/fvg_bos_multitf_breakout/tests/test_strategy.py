import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.fvg_bos_multitf_breakout import FvgBosMultitfBreakout, FvgBosMultitfBreakoutConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = FvgBosMultitfBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = FvgBosMultitfBreakout(config)
        self.assertEqual(strategy.config.fvg_length, 3)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _Side
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.fvg_bos_multitf_breakout import strategy as strategy_module
from strategies.fvg_bos_multitf_breakout import FvgBosMultitfBreakout as _Strategy, FvgBosMultitfBreakoutConfig as _Config

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "fvg-bos-multitf-breakout"
V3_INSTRUMENT = "V3TEST-PERP.BINANCE"
V3_BAR = _BarType.from_str("V3TEST-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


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
    with _patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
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
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _Strategy(_config())
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant["venues"].values():
            assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert profile["shorting_required"] is True and manifest["taxonomy"]["directionality"] == "long_short"
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= {
        c["kind"] for c in manifest["risk_controls"]}
    assert all(len(item) <= 256 for item in manifest["limitations"])
    assert definitions["stop_loss_factor"]["constraints"]["minimum"] > 0


def _market_bar(high, low, close):
    return _NS(bar_type=V3_BAR, high=_NS(as_double=lambda: high),
               low=_NS(as_double=lambda: low), close=_NS(as_double=lambda: close),
               open=_NS(as_double=lambda: close), ts_event=0)


from collections import deque as _deque


def _bar_stub(*, long=False, short=False, pending=False, bracket_side=None, stop=0.0, target=0.0,
              signal=None, open_positions=None):
    calls = []
    state = {"positions": [object()] if (long or short) else [] if open_positions is None else open_positions}
    stub = _NS(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=_NS(instrument_id=V3_INSTRUMENT, stop_loss_factor=0.8, risk_reward=2.0),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _stop_price=stop, _take_profit_price=target, _bracket_side=bracket_side,
        _daily_bars=_deque(maxlen=3), _bos_up=False, _bos_down=False, _bos_high=0.0, _bos_low=0.0,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _qty=lambda price: calls.append(("size", price)) or 1.0,
        order_factory=_NS(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("submit", order["order_side"], order["quantity"])),
    )
    if signal == "long":
        # FVG up: current low 111 > h1 110 and l1 101 > h2 100; close 115 below BOS high 120.
        stub._daily_bars.extend([(95.0, 100.0, 90.0, 95.0), (105.0, 110.0, 101.0, 105.0)])
        stub._bos_up, stub._bos_high = True, 120.0
    elif signal == "short":
        # FVG down: current high 109 < l1 110 and h1 119 < l2 120; close 105 above BOS low 100.
        stub._daily_bars.extend([(125.0, 130.0, 120.0, 125.0), (115.0, 119.0, 110.0, 115.0)])
        stub._bos_down, stub._bos_low = True, 100.0
    for name in ("_bracket_hit", "_latch_exit", "_is_flat", "_enter", "_clear_bracket"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


LONG_BAR = (116.0, 111.0, 115.0)
SHORT_BAR = (109.0, 104.0, 105.0)


def _run(stub, high, low, close):
    _Strategy._on_signal_bar(stub, _market_bar(high, low, close), trade=True)


def test_flat_long_signal_sizes_submits_and_records_bracket():
    stub, calls, _ = _bar_stub(signal="long")
    _run(stub, *LONG_BAR)
    assert calls == [("size", 115.0), ("submit", _Side.BUY, 1.0)]
    assert stub._bracket_side == _Side.BUY
    assert stub._stop_price == pytest.approx(111.0 * 0.8)
    assert stub._take_profit_price == pytest.approx(111.0 + 5.0 * 2.0)


def test_long_bracket_stop_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, bracket_side=_Side.BUY, stop=88.8, target=121.0)
    _run(stub, 100.0, 88.9, 95.0)
    assert calls == []
    _run(stub, 100.0, 88.8, 95.0)
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._bracket_side is None


def test_short_bracket_stop_uses_recorded_levels():
    stub, calls, _ = _bar_stub(short=True, bracket_side=_Side.SELL, stop=130.0, target=90.0)
    _run(stub, 129.9, 95.0, 100.0)
    assert calls == []
    _run(stub, 130.0, 95.0, 100.0)
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_restart_position_without_recorded_bracket_is_closed_via_latch():
    # After a restart the entry-bar bracket is gone: the open position is closed, never held.
    stub, calls, _ = _bar_stub(long=True)
    _run(stub, 101.0, 99.0, 100.0)
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True
    stub2, calls2, _ = _bar_stub(short=True, bracket_side=_Side.BUY, stop=1.0, target=1e9)
    _run(stub2, 101.0, 99.0, 100.0)
    assert ("close", V3_INSTRUMENT, True) in calls2


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signal="long")
    stub._exit_pending = True
    _run(stub, *LONG_BAR)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "submit"]
    stub._has_pending = lambda: False
    stub._daily_bars.pop()  # replay the same FVG window on the next bar
    _run(stub, *LONG_BAR)
    assert stub._exit_pending is False and calls[-1] == ("submit", _Side.BUY, 1.0)


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, bracket_side=_Side.SELL, stop=1e9, target=1.0, signal="long")
    _run(stub, *LONG_BAR)
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (_Side.BUY, 111.0, 116.0, 115.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "submit"]
    stub._deferred_entry = (_Side.BUY, 111.0, 116.0, 115.0)
    state["positions"] = []
    stub._has_pending = lambda: True
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "submit"]
    stub._deferred_entry = (_Side.BUY, 111.0, 116.0, 115.0)
    stub._has_pending = lambda: False
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("submit", _Side.BUY, 1.0) and stub._bracket_side == _Side.BUY


def test_short_signal_same_side_hold_pending_guard_and_rejected_sizing():
    stub, calls, _ = _bar_stub(signal="short")
    _run(stub, *SHORT_BAR)
    assert calls[-1] == ("submit", _Side.SELL, 1.0)
    assert stub._stop_price == pytest.approx(109.0 * 0.8)
    stub2, calls2, _ = _bar_stub(long=True, bracket_side=_Side.BUY, stop=1.0, target=1e9, signal="long")
    _run(stub2, *LONG_BAR)
    assert calls2 == []
    stub3, calls3, _ = _bar_stub(signal="long", pending=True)
    _run(stub3, *LONG_BAR)
    assert calls3 == []
    stub4, calls4, _ = _bar_stub(signal="long")
    stub4._qty = lambda price: None
    _run(stub4, *LONG_BAR)
    assert calls4 == [] and stub4._bracket_side is None


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5},
                                       {"stop_loss_factor": 0.005}, {"stop_loss_factor": 1.5}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
