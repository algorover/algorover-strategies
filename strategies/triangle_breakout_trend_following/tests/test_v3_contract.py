"""Strategy Refactor V3 managed legs, leg bound, stop latch and restart tests."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.triangle_breakout_trend_following import strategy as module
from strategies.triangle_breakout_trend_following import TriangleBreakoutTrendFollowing as CLS
from strategies.triangle_breakout_trend_following import (
    TriangleBreakoutTrendFollowingConfig as CFG,
)

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = InstrumentId.from_str("ETHUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())["strategy"]


def _sizing_strategy(**overrides):
    return SimpleNamespace(
        config=SimpleNamespace(**{**_preset(), **overrides}), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(current_equity=equity or strategy.config.initial_capital,
                               current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = CLS._quantity(strategy, 100.0)
    reader.assert_called_once_with(strategy.portfolio, strategy.cache,
                                   [strategy.config.instrument_id], fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [10.0, 5.0])
def test_approval_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    c = _preset()
    quantity = _size(_sizing_strategy(leverage=leverage))
    expected = c["initial_capital"] * leverage * c["order_fraction"] / (100.0 * 2.0)
    assert float(quantity) == pytest.approx(expected, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "triangle-breakout-trend-following"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_rejects_excess_exposure(kind, capsys):
    strategy = _sizing_strategy()
    c = strategy.config
    cap = c.initial_capital * c.max_equivalent_leverage
    kwargs = {"position": {"gross": cap}, "reservation": {"reserved": cap}}[kind]
    assert _size(strategy, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_second_leg_fits_with_first_counted_and_third_rejected(capsys):
    strategy = _sizing_strategy()
    strategy.config.max_equivalent_leverage = strategy.config.leverage * strategy.config.max_total_exposure_fraction  # Explicit ladder test cap.
    c = strategy.config
    leg = c.initial_capital * c.leverage * c.order_fraction
    assert _size(strategy, gross=leg) is not None
    capsys.readouterr()
    assert _size(strategy, gross=2 * leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_every_sizing_call_passes_explicit_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not attrs & {"balance_total", "balance_free", "account_for_venue"}


class _Ema:
    def __init__(self, value):
        self.value, self.initialized = value, True

    def update_raw(self, close):
        pass


def _stub(*, flat_after: int, avg=100.0, pending=False, entry_count=1, triangle=False):
    calls, state = [], {"bars": 0}
    stub = SimpleNamespace(
        config=SimpleNamespace(**{**_preset(), "instrument_id": INSTRUMENT, "bar_type": "BAR"}),
        instrument=object(), id="S", _exit_pending=False, entry_count=entry_count,
        fast_ema=_Ema(110.0), slow_ema=_Ema(100.0), trend_ema=_Ema(90.0),
        previous_closes=[98.0, 100.0, 100.0, 100.0, 100.0, 102.0] if triangle else [], previous_fast=110.0, previous_slow=100.0,
        portfolio=SimpleNamespace(is_net_long=lambda ident: state["bars"] < flat_after,
                                  is_flat=lambda ident: state["bars"] >= flat_after),
        cache=SimpleNamespace(positions_open=lambda **kw: (
            [SimpleNamespace(avg_px_open=avg)] if state["bars"] < flat_after else [])),
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _submit_entry=Mock(),
        _update_indicators=lambda close: None,
    )
    for name in ("_latch_exit", "_average_entry_price"):
        setattr(stub, name, getattr(CLS, name).__get__(stub))
    return stub, calls, state


def _bar(close, low=None, high=None):
    return SimpleNamespace(bar_type="BAR", close=SimpleNamespace(as_double=lambda: close),
                           low=SimpleNamespace(as_double=lambda: close if low is None else low),
                           high=SimpleNamespace(as_double=lambda: close if high is None else high))


def test_stop_latches_reduce_only_close_until_flat():
    stub, calls, state = _stub(flat_after=2)
    CLS.on_bar(stub, _bar(95.0))
    assert calls == []  # close exactly at the 5% stop is not below it
    CLS.on_bar(stub, _bar(94.99))
    assert calls == ["cancel", ("close", True)] and stub._exit_pending
    state["bars"] = 1
    CLS.on_bar(stub, _bar(100.0))
    assert calls[-2:] == ["cancel", ("close", True)] and stub._exit_pending
    stub._submit_entry.assert_not_called()
    state["bars"] = 2
    CLS.on_bar(stub, _bar(100.0))
    assert not stub._exit_pending


def test_latch_waits_for_pending_orders_when_flat():
    stub, calls, _ = _stub(flat_after=0, pending=True, triangle=True)
    stub._exit_pending = True
    CLS.on_bar(stub, _bar(99.0, low=99.5, high=99.9))
    assert calls == ["cancel"] and stub._exit_pending
    stub._submit_entry.assert_not_called()


def test_second_leg_submitted_below_average_then_limit_reached():
    stub, calls, _ = _stub(flat_after=9, entry_count=1, triangle=True)
    CLS.on_bar(stub, _bar(99.7, low=99.5, high=99.9))
    stub._submit_entry.assert_called_once_with(99.7)
    stub.entry_count = 2
    CLS.on_bar(stub, _bar(99.7, low=99.5, high=99.9))
    assert stub._submit_entry.call_count == 1 and calls == []


def test_restart_unknown_leg_count_blocks_adds_and_missing_avg_latches():
    stub, calls, _ = _stub(flat_after=9, entry_count=0, triangle=True)
    CLS.on_bar(stub, _bar(99.7, low=99.5, high=99.9))
    stub._submit_entry.assert_not_called()
    assert stub.entry_count == 2 and calls == []
    stub, calls, _ = _stub(flat_after=9, avg=0.0)
    CLS.on_bar(stub, _bar(100.0))
    assert calls == ["cancel", ("close", True)] and stub._exit_pending


def test_invalid_config_rejected():
    with pytest.raises(ValueError, match="exposure envelope"):
        CLS(CFG(instrument_id=INSTRUMENT, bar_type=BAR_TYPE, order_fraction=0.07))
    with pytest.raises(ValueError, match="stop_loss_percent"):
        CLS(CFG(instrument_id=INSTRUMENT, bar_type=BAR_TYPE, stop_loss_percent=0.01))


def test_preset_loads_and_manifest_matches():
    preset = _preset()
    config = CFG.parse(json.dumps(preset))
    CLS(config)
    assert config.order_fraction == pytest.approx(3 * 1860.57 / (10000.0 * 10.0), abs=1e-6)
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert definitions.keys() == preset.keys()
    profile = manifest["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == preset["leverage"]
    venue = json.loads((PACKAGE / "configs/default.json").read_text())["backtest"]["venues"]["BINANCE"]
    assert venue["starting_balance"] == preset["initial_capital"]
    assert venue["default_leverage"] == preset["leverage"]
