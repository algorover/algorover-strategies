"""Strategy Refactor V3 managed sizing, exit latch and preset tests for Tortoise."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tortoise import strategy as module
from strategies.tortoise import Tortoise as CLS
from strategies.tortoise import TortoiseConfig as CFG
from strategies.tortoise.strategy import _is_dca_due, _pick_next_dca_asset

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = InstrumentId.from_str("ETHUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
DAY_NS = 86_400 * 1_000_000_000


def _preset(name="default") -> dict:
    return json.loads((PACKAGE / f"configs/{name}.json").read_text())["strategy"]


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
        result = CLS._position_quantity(strategy, 100.0)
    reader.assert_called_once_with(strategy.portfolio, strategy.cache,
                                   [strategy.config.instrument_id], fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_dca_scheduler_helpers():
    assert _is_dca_due(None, 10.0) and not _is_dca_due(5.0, 10.0)
    assert _pick_next_dca_asset(["eth"], {"ETH": 0.0}, 10.0, 20.0) == "ETH"
    assert _pick_next_dca_asset(["eth"], {"ETH": 15.0}, 10.0, 20.0) is None


@pytest.mark.parametrize("leverage", [1.0, 2.0])
def test_approval_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    c = _preset()
    quantity = _size(_sizing_strategy(leverage=leverage, max_equivalent_leverage=leverage))
    expected = c["initial_capital"] * leverage * c["order_fraction"] / (100.0 * 2.0)
    assert float(quantity) == pytest.approx(expected, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "tortoise"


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


def test_pyramiding_source_bound_shrinks_last_slice_and_stops_at_limit(capsys):
    strategy = _sizing_strategy(allow_pyramiding=True, max_total_exposure_fraction=1.0)
    # 0.95 x 100000 bound, 90000 already held: last slice shrinks to the 5000 remainder.
    quantity = _size(strategy, gross=90000.0)
    assert float(quantity) == pytest.approx(5000.0 / 200.0, abs=0.01)
    capsys.readouterr()
    assert _size(strategy, gross=95000.0) is None  # source bound reached: no add


def test_every_sizing_call_passes_explicit_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not attrs & {"balance_total", "balance_free", "account_for_venue", "margin_pct"}


def _stub(*, flat_after: int, avg=100.0, pending=False):
    calls, state = [], {"bars": 0}
    orders = lambda **kw: ["o"] if pending else []  # noqa: E731
    stub = SimpleNamespace(
        config=SimpleNamespace(**{**_preset(), "instrument_id": INSTRUMENT}),
        instrument=object(), id="S", _exit_pending=False, _started_ts=0.0,
        _entry_ts_ns=0, _peak_price=100.0, _signaled={}, _dca_history={}, _asset_key="ETHUSDT",
        portfolio=SimpleNamespace(is_net_long=lambda ident: state["bars"] < flat_after,
                                  is_flat=lambda ident: state["bars"] >= flat_after),
        cache=SimpleNamespace(
            positions_open=lambda **kw: ([SimpleNamespace(avg_px_open=avg)]
                                         if state["bars"] < flat_after else []),
            orders_open=orders, orders_inflight=orders),
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _enter=Mock(), _dca_due=lambda now: True, _current_exposure_fraction=lambda p: 0.0,
    )
    for name in ("_latch_exit", "_manage_long", "_average_entry_price", "_return_on_equity",
                 "_active_lock_pct", "_prune_signaled", "_was_recently_signaled", "_record_dca"):
        setattr(stub, name, getattr(CLS, name).__get__(stub))
    return stub, calls, state


def _bar(close, ts=DAY_NS):
    return SimpleNamespace(close=SimpleNamespace(as_double=lambda: close), ts_event=ts)


def test_loss_exit_latches_reduce_only_close_until_flat():
    stub, calls, state = _stub(flat_after=2)
    CLS._evaluate_bar(stub, _bar(89.9), historical=False)  # -10.1% ROE at leverage 1
    assert calls == ["cancel", ("close", True)] and stub._exit_pending
    state["bars"] = 1
    CLS._evaluate_bar(stub, _bar(100.0), historical=False)
    assert calls[-2:] == ["cancel", ("close", True)] and stub._exit_pending
    stub._enter.assert_not_called()
    state["bars"] = 2
    CLS._evaluate_bar(stub, _bar(100.0, ts=2 * DAY_NS), historical=False)
    assert not stub._exit_pending


def test_hard_timeout_closes_reduce_only():
    stub, calls, _ = _stub(flat_after=5)
    CLS._evaluate_bar(stub, _bar(100.5, ts=11 * DAY_NS), historical=False)
    assert calls == ["cancel", ("close", True)] and stub._exit_pending


def test_latch_waits_for_pending_orders_when_flat():
    stub, calls, _ = _stub(flat_after=0, pending=True)
    stub._exit_pending = True
    CLS._evaluate_bar(stub, _bar(100.0), historical=False)
    assert calls == ["cancel"] and stub._exit_pending
    stub._enter.assert_not_called()


def test_restart_without_average_price_latch_closes_without_entry():
    stub, calls, _ = _stub(flat_after=5, avg=0.0)
    CLS._evaluate_bar(stub, _bar(100.0), historical=False)
    assert calls == ["cancel", ("close", True)] and stub._exit_pending
    stub._enter.assert_not_called()


def test_long_without_pyramiding_does_not_add():
    stub, calls, _ = _stub(flat_after=5)
    CLS._evaluate_bar(stub, _bar(100.5), historical=False)
    assert calls == []
    stub._enter.assert_not_called()


def test_invalid_config_rejected():
    with pytest.raises(ValueError, match="exposure envelope"):
        CLS(CFG(instrument_id=INSTRUMENT, bar_type=BAR_TYPE, order_fraction=0.25))
    with pytest.raises(ValueError, match="max_leverage"):
        CLS(CFG(instrument_id=INSTRUMENT, bar_type=BAR_TYPE, leverage=4.0))
    with pytest.raises(ValueError, match="phase1_max_loss_pct"):
        CLS(CFG(instrument_id=INSTRUMENT, bar_type=BAR_TYPE, phase1_max_loss_pct=0.01))


@pytest.mark.parametrize("name", ["default", "research"])
def test_presets_load(name):
    CLS(CFG.parse(json.dumps(_preset(name))))


def test_manifest_matches_preset():
    preset = _preset()
    assert preset["leverage"] * preset["order_fraction"] == pytest.approx(0.14)  # margin_pct 14 x 1
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert definitions.keys() == preset.keys()
    assert definitions["allow_pyramiding"]["editable"] is False
    profile = manifest["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == preset["leverage"]
    venue = json.loads((PACKAGE / "configs/default.json").read_text())["backtest"]["venues"]["BINANCE"]
    assert venue["starting_balance"] == preset["initial_capital"]
    assert venue["default_leverage"] == preset["leverage"]
