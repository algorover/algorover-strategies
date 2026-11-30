import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.donchian_atr_interval_dca_long import (
    DonchianAtrIntervalDcaLong,
    DonchianAtrIntervalDcaLongConfig,
)
from strategies.donchian_atr_interval_dca_long import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"


def _bar(spec: str, close: float, ts: int, *, spread: float = 2.0) -> Bar:
    bar_type = BarType.from_str(f"BTCUSDT-PERP.BINANCE-{spec}")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = DonchianAtrIntervalDcaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = DonchianAtrIntervalDcaLong(config)
        self.assertEqual(strategy.config.donchian_length, 20)

    def test_advance_synthetic_bars(self) -> None:
        config = DonchianAtrIntervalDcaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = DonchianAtrIntervalDcaLong(config)
        for i in range(30):
            strategy._update_htf(_bar("4-HOUR-LAST-EXTERNAL", 100.0 + i, i))
        for i in range(30, 50):
            strategy._advance(_bar("1-HOUR-LAST-EXTERNAL", 95.0 + (i % 3), i), trade=False)


# --- Strategy Refactor V3 contract -------------------------------------------------


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _instrument():
    return SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                           make_qty=lambda raw, round_down: _Qty(int(raw * 100) / 100))


class _Qty(float):
    def as_double(self) -> float:
        return float(self)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
                           instrument=_instrument())


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = DonchianAtrIntervalDcaLong._slice_qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    assert one == pytest.approx(100000.0 * 1.0 * 0.01 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "donchian-atr-interval-dca-long"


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


def test_last_allowed_leg_fits_envelope_and_next_leg_exposure_rejected(capsys):
    stub = _sizing_stub()
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    legs = cfg.max_legs
    # Every earlier leg is held as gross exposure: the last allowed leg is approved.
    assert _size(stub, gross=leg * (legs - 1)) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    # Once the whole measured envelope is held, the next leg is rejected by the cap.
    envelope = cfg.initial_capital * cfg.max_equivalent_leverage
    assert _size(stub, gross=envelope - leg / 2) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _position(qty, avg=100.0):
    return SimpleNamespace(quantity=_Qty(qty), avg_px_open=avg)


def _bar_stub(*, positions=(), pending=False, action=None, base=None):
    calls = []
    state = {"positions": list(positions), "pending": pending}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, htf_bar_type=HTF, instrument=_instrument(),
        config=SimpleNamespace(**cfg),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _base_price=base,
        _advance=lambda bar, trade: action,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _slice_qty=lambda price: _Qty(1.0),
        submit_order=lambda order: calls.append(("submit", order.side, order.quantity,
                                                 order.reduce_only)),
        order_factory=SimpleNamespace(market=lambda instrument_id, order_side, quantity,
                                      reduce_only=False: SimpleNamespace(
                                          side=order_side, quantity=float(quantity),
                                          reduce_only=reduce_only)),
    )
    for name in ("_position", "_stop_hit", "_latch_exit", "_leg_budget", "_open_legs",
                 "_buy_leg", "_sell_slice"):
        setattr(stub, name, MethodType(getattr(DonchianAtrIntervalDcaLong, name), stub))
    return stub, calls, state


BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
HTF = BarType.from_str("SOLUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _leg_qty(stub, legs, avg=100.0):
    budget = stub.config.initial_capital * stub.config.leverage * stub.config.order_fraction
    # Quantities round down, so held cost sits just below the exact leg budget.
    return legs * budget / (avg * 2.0) - 0.004


def test_last_allowed_leg_submits_and_next_leg_is_blocked():
    from nautilus_trader.model.enums import OrderSide
    stub, calls, state = _bar_stub(action="add_buy", base=110.0)
    legs = stub.config.max_legs
    state["positions"] = [_position(_leg_qty(stub, legs - 1))]
    DonchianAtrIntervalDcaLong.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("submit", OrderSide.BUY, 1.0, False)]
    assert stub._base_price == 100.0
    calls.clear()
    state["positions"] = [_position(_leg_qty(stub, legs))]
    DonchianAtrIntervalDcaLong.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_partially_trimmed_leg_still_counts_toward_bound():
    stub, _, state = _bar_stub()
    state["positions"] = [_position(_leg_qty(stub, 2) + 1.0)]
    assert stub._open_legs() == 3


def test_trim_is_reduce_only_and_capped_at_actual_position():
    from nautilus_trader.model.enums import OrderSide
    stub, calls, state = _bar_stub(action="trim_sell", base=90.0)
    state["positions"] = [_position(3.0)]
    DonchianAtrIntervalDcaLong.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("submit", OrderSide.SELL, 3.0, True)]
    assert stub._base_price is None
    calls.clear()
    stub._base_price = 90.0
    state["positions"] = [_position(100.0)]
    DonchianAtrIntervalDcaLong.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    # One leg budget (1000 / (100 * 2)) from the actual position, not entry sizing.
    assert calls == [("submit", OrderSide.SELL, 5.0, True)]


def test_stop_loss_cancels_and_closes_reduce_only_then_latches():
    stub, calls, state = _bar_stub(action=None, base=110.0)
    state["positions"] = [_position(5.0, avg=100.0)]
    DonchianAtrIntervalDcaLong.on_bar(stub, _market_bar(80.0, 70.01, 75.0))
    assert calls == []
    stub._advance = lambda bar, trade: "add_buy"
    DonchianAtrIntervalDcaLong.on_bar(stub, _market_bar(80.0, 70.0, 75.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    calls.clear()
    state["positions"] = []
    state["pending"] = True
    DonchianAtrIntervalDcaLong.on_bar(stub, _market_bar(80.0, 70.0, 75.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "submit"]
    state["pending"] = False
    DonchianAtrIntervalDcaLong.on_bar(stub, _market_bar(80.0, 70.0, 75.0))
    assert stub._exit_pending is False and stub._base_price is None
    assert not [c for c in calls if c[0] == "submit"]


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DonchianAtrIntervalDcaLongConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_legs": 38},
    {"max_total_exposure_fraction": 1.5, "max_legs": 1},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DonchianAtrIntervalDcaLong(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DonchianAtrIntervalDcaLong(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    c = strategy.config
    assert c.initial_capital == venue["starting_balance"]
    assert c.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= c.leverage
    assert c.leverage * c.order_fraction == pytest.approx(0.01)
    assert c.order_fraction * c.max_legs <= c.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()
