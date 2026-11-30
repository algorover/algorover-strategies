import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.mtf_rsi_grid_oscillation_flip import (
    MtfRsiGridOscillationFlip,
    MtfRsiGridOscillationFlipConfig,
)


def _bar(spec: str, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str(f"BTCUSDT-PERP.BINANCE-{spec}")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 30:.2f}"),
        low=Price.from_str(f"{close - 30:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(1500),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MtfRsiGridOscillationFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        MtfRsiGridOscillationFlip(config)

    def test_advance_synthetic_bars(self):
        config = MtfRsiGridOscillationFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = MtfRsiGridOscillationFlip(config)
        for i in range(60):
            strategy._advance_htf1(_bar("15-MINUTE-LAST-EXTERNAL", 50000.0 + i, i + 1))
            strategy._advance_htf2(_bar("4-HOUR-LAST-EXTERNAL", 50000.0 + i * 3, i + 1))
            strategy._advance(_bar("1-HOUR-LAST-EXTERNAL", 50000.0 + i * 2, i + 1), trade=False)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.mtf_rsi_grid_oscillation_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Cls = strategy_module.MtfRsiGridOscillationFlip
CfgCls = strategy_module.MtfRsiGridOscillationFlipConfig


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *args, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Cls._qty(stub, 100.0, *args)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=2.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=2.0))
    _event(capsys)
    assert one == pytest.approx(100000.0 * 1.0 * 0.01 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 2.0 * 0.01 / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "mtf-rsi-grid-oscillation-flip"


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
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CfgCls(**cfg)


@pytest.mark.parametrize("overrides", [{"max_total_exposure_fraction": 0.1}, {"max_grid": 6}, {"lot_multiplier": 2.0}, {"max_total_exposure_fraction": 1.2}, {"stop_loss_pct": 100.0}, {"stop_loss_pct": 0.05}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Legacy account-balance base_equity_fraction 0.01 at the original venue leverage 1.
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(1000.0)
    assert notional >= 5.0  # venue minimum notional
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_pct",):
        assert definitions[name]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_martingale_legs_scale_and_last_allowed_leg_succeeds(capsys):
    stub = _sizing_stub(lot_multiplier=1.5, max_grid=5)
    # Use an explicit leverage cap for this ladder-boundary scenario.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    base = 100000.0 * 0.01
    assert float(_size(stub, 4)) == pytest.approx(base * 1.5 ** 4 / 200.0, abs=0.01)
    _event(capsys)
    held = base * sum(1.5 ** k for k in range(4))
    assert _size(stub, 4, gross=held) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    # A sixth leg (level 5) would exceed the measured envelope.
    assert _size(stub, 5, gross=held + base * 1.5 ** 4) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_stop_loss_hit_uses_scaled_boundaries():
    stop_loss_hit = strategy_module.stop_loss_hit
    assert stop_loss_hit(1, 90.0, 95.0, 100.0, 10.0)
    assert not stop_loss_hit(1, 90.01, 95.0, 100.0, 10.0)
    assert stop_loss_hit(-1, 100.0, 110.0, 100.0, 10.0)
    assert not stop_loss_hit(-1, 100.0, 109.99, 100.0, 10.0)


def _signals(buy=True, sell=False, reverse=False, grid_space=2.0):
    return {"buy": buy, "sell": sell, "reverse": reverse, "grid_space": grid_space}


def _bar_stub(*, side=0, pending=False, signals=None, avg_px_open=100.0, positions=None,
              grid_level=0, last_entry=0.0, target=False, drawdown=False):
    calls = []
    state = {"side": side, "pending": pending, "signals": signals or _signals(),
             "positions": ([SimpleNamespace(avg_px_open=avg_px_open)] if side else [])
             if positions is None else positions}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT, "max_grid": 5}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), instrument=object(), signal_bar_type="BT",
        htf1_bar_type="H1", htf2_bar_type="H2",
        _exit_pending=False, _grid_level=grid_level, _last_entry_price=last_entry,
        _target_reached=target,
        portfolio=SimpleNamespace(is_net_long=lambda i: state["side"] > 0,
                                  is_net_short=lambda i: state["side"] < 0),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _maybe_reset_day=lambda bar: None,
        _advance=lambda bar, trade: state["signals"],
        _check_daily_target=lambda price: target,
        _check_drawdown=lambda price: drawdown,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda s, price, level: calls.append(("enter", s, price, level)) or True,
    )
    for name in ("_latch_exit", "_average_entry", "_stop_triggered", "_enter_grid", "_flatten_all"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, state


def _stub_bar(high, low, close):
    return SimpleNamespace(bar_type="BT",
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_entry_then_grid_adds_up_to_source_bound():
    stub, calls, state = _bar_stub()
    Cls.on_bar(stub, _stub_bar(100.5, 99.5, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0, 0)] and stub._grid_level == 1
    state.update(side=1, positions=[SimpleNamespace(avg_px_open=100.0)])
    price = 100.0
    for level in range(1, 5):
        price = round(price - 2.1, 6)
        Cls.on_bar(stub, _stub_bar(price + 0.5, price - 0.5, price))
        assert calls[-1] == ("enter", OrderSide.BUY, price, level)
    assert stub._grid_level == 5
    Cls.on_bar(stub, _stub_bar(price - 2.0, price - 3.0, price - 2.5))
    assert len([c for c in calls if c[0] == "enter"]) == 5  # max_grid legs


def test_reverse_signal_closes_without_opening_same_bar():
    stub, calls, _ = _bar_stub(side=1, signals=_signals(buy=False, sell=True, reverse=True),
                               grid_level=2, last_entry=100.0)
    Cls.on_bar(stub, _stub_bar(100.5, 99.5, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._grid_level == 0


def test_stop_touch_closes_reduce_only_and_latches_until_flat():
    stub, calls, state = _bar_stub(side=1, grid_level=1, last_entry=100.0,
                                   signals=_signals(grid_space=50.0))
    Cls.on_bar(stub, _stub_bar(100.0, 90.01, 95.0))
    assert calls == []
    Cls.on_bar(stub, _stub_bar(100.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state.update(side=0, positions=[], pending=True)
    Cls.on_bar(stub, _stub_bar(96.0, 95.0, 95.5))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    Cls.on_bar(stub, _stub_bar(96.0, 95.0, 95.5))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 95.5, 0)


def test_drawdown_guard_and_daily_target_latch_close():
    stub, calls, _ = _bar_stub(side=1, drawdown=True)
    Cls.on_bar(stub, _stub_bar(100.5, 99.5, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub, calls, _ = _bar_stub(side=0, target=True)
    Cls.on_bar(stub, _stub_bar(100.5, 99.5, 100.0))
    assert not [c for c in calls if c[0] == "enter"]


def test_restart_rebuilds_stop_from_average_entry_without_grid_state():
    stub, calls, _ = _bar_stub(side=1, grid_level=0, last_entry=0.0, signals=None)
    stub._advance = lambda bar, trade: None
    Cls.on_bar(stub, _stub_bar(100.0, 90.01, 95.0))
    assert calls == []
    Cls.on_bar(stub, _stub_bar(100.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_position_record_is_closed():
    stub, calls, _ = _bar_stub(side=1, positions=[])
    Cls.on_bar(stub, _stub_bar(100.5, 99.5, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_no_account_balance_reads_for_equity():
    source = (PACKAGE / "strategy.py").read_text()
    assert "account_for_venue" not in source and "balance_total" not in source
