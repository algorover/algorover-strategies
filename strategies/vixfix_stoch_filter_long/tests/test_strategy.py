import unittest
from datetime import datetime
from datetime import timezone

from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity

from strategies.vixfix_stoch_filter_long import VixfixStochFilterLong, VixfixStochFilterLongConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int, high: float | None = None, low: float | None = None) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    hi = high if high is not None else close + 2.0
    lo = low if low is not None else close - 2.0
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 0.5:.2f}"),
        high=Price.from_str(f"{hi:.2f}"),
        low=Price.from_str(f"{lo:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = VixfixStochFilterLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = VixfixStochFilterLong(config)
        self.assertEqual(strategy.config.lookback_std, 22)

    def test_advance_warmup_path(self):
        config = VixfixStochFilterLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = VixfixStochFilterLong(config)
        for index in range(1, 60):
            strategy._advance(_make_bar(100.0 + index * 0.1, index=index), trade=False)
        result = strategy._advance(_make_bar(106.0, index=60), trade=True)
        self.assertIsNotNone(result)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402

from algorover_backtest_core.discovery import resolve_strategy  # noqa: E402
from strategies.vixfix_stoch_filter_long import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Cls = strategy_module.VixfixStochFilterLong
CfgCls = strategy_module.VixfixStochFilterLongConfig


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = Cls._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_discovery_resolves_package_exports():
    descriptor = resolve_strategy("vixfix_stoch_filter_long",
                                  strategies_root=Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is Cls
    assert descriptor.config_cls is CfgCls


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=2.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=2.0))
    _event(capsys)
    assert one == pytest.approx(100000.0 * 1.0 * 0.3 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 2.0 * 0.3 / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "vixfix-stoch-filter-long"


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


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.2}, {"max_total_exposure_fraction": 1.2},
    {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"leverage": 0.5},
])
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
    assert profile["shorting_required"] is False
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(30000.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


class _Harness:
    """Minimal on_bar harness with a fake portfolio/cache."""

    def __init__(self, *, qty=0.0, avg=100.0, pending=False, record=True, entry=False, exit_=False):
        self.calls = []
        self.state = {"qty": qty, "pending": pending}
        cfg = _config()
        state = self.state

        class _Portfolio:
            def is_net_long(self, _):
                return state["qty"] > 0

            def is_flat(self, _):
                return state["qty"] == 0

        class _Cache:
            def positions_open(self, **_):
                return [SimpleNamespace(avg_px_open=avg)] if state["qty"] and record else []

            def orders_open(self, **_):
                return [1] if state["pending"] else []

            def orders_inflight(self, **_):
                return []

        stub = SimpleNamespace(
            id="S-1", config=cfg, instrument=object(), signal_bar_type=cfg.bar_type,
            portfolio=_Portfolio(), cache=_Cache(), _exit_pending=False,
            _advance=lambda bar, trade: {"long_entry": entry, "exit_long": exit_},
            cancel_all_orders=lambda i: self.calls.append(("cancel",)),
            close_all_positions=lambda i, reduce_only: self.calls.append(("close", reduce_only)),
            _enter=lambda price: self.calls.append(("enter", price)),
        )
        for name in ("_stop_hit", "_latch_exit", "_has_pending"):
            setattr(stub, name, MethodType(getattr(Cls, name), stub))
        self.stub = stub

    def bar(self, low, close=100.0):
        bar = SimpleNamespace(bar_type=self.stub.config.bar_type,
                              low=SimpleNamespace(as_double=lambda: low),
                              close=SimpleNamespace(as_double=lambda: close))
        Cls.on_bar(self.stub, bar)


def test_percent_stop_closes_reduce_only_and_latches_until_flat():
    h = _Harness(qty=1.0, avg=100.0, entry=True)
    h.bar(low=95.0, close=96.0)  # 95 * 100 <= 100 * (100 - 5)
    assert h.calls == [("cancel",), ("close", True)]
    assert h.stub._exit_pending is True
    h.calls.clear()
    h.bar(low=99.0)
    assert h.calls == [("cancel",), ("close", True)]
    h.state["qty"] = 0.0
    h.state["pending"] = True
    h.calls.clear()
    h.bar(low=99.0)
    assert ("enter", 100.0) not in h.calls and h.stub._exit_pending is True
    h.state["pending"] = False
    h.calls.clear()
    h.bar(low=99.0)
    assert h.stub._exit_pending is False
    assert h.calls == [("cancel",), ("enter", 100.0)]


def test_single_position_never_adds_and_signal_exit_is_reduce_only():
    h = _Harness(qty=1.0, avg=100.0, entry=True)
    h.bar(low=95.01)
    assert h.calls == []
    h = _Harness(qty=1.0, avg=100.0, exit_=True)
    h.bar(low=99.0)
    assert h.calls == [("close", True)]


def test_restart_position_rebuilds_stop_from_avg_px_open():
    h = _Harness(qty=1.0, avg=200.0)
    h.bar(low=191.0)
    assert h.calls == []
    h.bar(low=190.0)
    assert h.calls == [("cancel",), ("close", True)]


def test_net_position_without_strategy_record_is_closed():
    h = _Harness(qty=1.0, record=False)
    h.bar(low=99.0)
    assert h.calls == [("cancel",), ("close", True)]
