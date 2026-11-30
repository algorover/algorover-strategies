import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_rsi_daily_rebuy_long import DualRsiDailyRebuyLong, DualRsiDailyRebuyLongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DualRsiDailyRebuyLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = DualRsiDailyRebuyLong(config)
        self.assertEqual(strategy.config.rsi_length, 7)



import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.data import BarType

from strategies.dual_rsi_daily_rebuy_long import strategy as strategy_module
from strategies.dual_rsi_daily_rebuy_long.strategy import DualRsiDailyRebuyLong, DualRsiDailyRebuyLongConfig


# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = DualRsiDailyRebuyLong._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    stub = _sizing_stub(leverage=1.0, max_equivalent_leverage=5.0)
    cfg = stub.config
    one = _size(stub)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg.initial_capital * 1.0 * cfg.order_fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"] == strategy_module.STRATEGY_SLUG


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualRsiDailyRebuyLongConfig(**cfg)


def test_bounded_pyramid_last_leg_approved_next_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    # Two filled legs: the third (last allowed) leg still fits the envelope.
    assert _size(stub, gross=leg * (cfg.max_entries - 1)) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    # All legs filled or reserved: a further leg is rejected by the exposure cap.
    assert _size(stub, gross=leg * (cfg.max_entries - 1), reserved=leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


INSTRUMENT = "ETHUSDT-PERP.BINANCE"
SIGNAL_BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
DAILY_BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar_stub(*, long=False, pending=False, prev_rsi=35.0, rsi=45.0, first=100.0, entries=1,
              open_positions=None):
    calls = []
    state = {"long": long, "positions": open_positions if open_positions is not None
             else ([SimpleNamespace(avg_px_open=100.0)] if long else [])}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, daily_bar_type=DAILY_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=8.0, max_entries=3,
                               rsi_buy_floor=40.0, rsi_sell_ceiling=60.0, daily_rsi_min=50.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _prev_rsi=prev_rsi, _daily_rsi_value=60.0, _first_buy_price=first if long else None,
        _entries=entries if long else 0, _exit_pending=False,
        _advance_signal=lambda bar: rsi,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )

    def _enter(side, price):
        calls.append(("enter", side, price))
        return True

    stub._enter = _enter
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(DualRsiDailyRebuyLong, name), stub))
    return stub, calls, state


def _market_bar(low, close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_first_entry_sets_reference_and_leg_count():
    stub, calls, _ = _bar_stub()
    DualRsiDailyRebuyLong.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    assert stub._first_buy_price == 100.0 and stub._entries == 1


def test_rebuy_last_allowed_leg_submits_and_next_is_blocked():
    stub, calls, _ = _bar_stub(long=True, entries=2)
    DualRsiDailyRebuyLong.on_bar(stub, _market_bar(94.0, 95.0))
    assert calls == [("enter", OrderSide.BUY, 95.0)] and stub._entries == 3
    DualRsiDailyRebuyLong.on_bar(stub, _market_bar(94.0, 95.0))
    assert calls == [("enter", OrderSide.BUY, 95.0)]


def test_rebuy_requires_price_below_first_entry_and_no_pending():
    stub, calls, _ = _bar_stub(long=True, entries=1)
    DualRsiDailyRebuyLong.on_bar(stub, _market_bar(99.0, 101.0))
    stub2, calls2, _ = _bar_stub(long=True, entries=1, pending=True)
    DualRsiDailyRebuyLong.on_bar(stub2, _market_bar(94.0, 95.0))
    assert calls == [] and calls2 == []


def test_stop_from_first_entry_latches_reduce_only_until_flat():
    stub, calls, state = _bar_stub(long=True, prev_rsi=50.0, rsi=50.0)
    DualRsiDailyRebuyLong.on_bar(stub, _market_bar(92.01, 93.0))
    assert calls == []
    DualRsiDailyRebuyLong.on_bar(stub, _market_bar(92.0, 93.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._first_buy_price is None
    # Still long next bar: keep closing, no entry even on a buy signal.
    stub._prev_rsi, stub._advance_signal = 35.0, (lambda bar: 45.0)
    DualRsiDailyRebuyLong.on_bar(stub, _market_bar(90.0, 91.0))
    assert calls[-1] == ("close", INSTRUMENT, True)
    assert not [c for c in calls if c[0] == "enter"]
    state.update(long=False, positions=[])
    stub._prev_rsi = 35.0
    DualRsiDailyRebuyLong.on_bar(stub, _market_bar(90.0, 91.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 91.0)


def test_restart_without_reference_uses_average_entry_or_exits():
    stub, calls, _ = _bar_stub(long=True, prev_rsi=50.0, rsi=50.0)
    stub._first_buy_price = None
    DualRsiDailyRebuyLong.on_bar(stub, _market_bar(92.0, 93.0))
    assert ("close", INSTRUMENT, True) in calls
    stub2, calls2, _ = _bar_stub(long=True, prev_rsi=50.0, rsi=50.0, open_positions=[])
    stub2._first_buy_price = None
    DualRsiDailyRebuyLong.on_bar(stub2, _market_bar(99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls2


def test_sell_signal_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, prev_rsi=65.0, rsi=55.0)
    DualRsiDailyRebuyLong.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualRsiDailyRebuyLong(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert (strategy.config.order_fraction * strategy.config.max_entries
            <= strategy.config.max_total_exposure_fraction <= 1.0)
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@pytest.mark.parametrize("overrides", [
    {"max_entries": 4},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualRsiDailyRebuyLong(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
