import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.vwap_bb_ema_golden_dip_long import VwapBbEmaGoldenDipLong, VwapBbEmaGoldenDipLongConfig


def _bar(close: float, *, open_: float | None = None, ts: int = 1) -> Bar:
    open_ = close - 20.0 if open_ is None else open_
    return Bar(
        bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(1000),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = VwapBbEmaGoldenDipLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_ema=5,
            slow_ema=8,
            bb_length=5,
            dip_lookback=3,
        )
        self.strategy = VwapBbEmaGoldenDipLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.max_legs, 2)

    def test_advance_numeric_path(self) -> None:
        close = 70000.0
        saw_signal = False
        for index in range(15):
            close += 300.0
            result = self.strategy._advance(_bar(close, ts=index + 1), trade=True)
            if result is None:
                continue
            saw_signal = True
            self.assertIn("initial_entry", result)
        self.assertTrue(saw_signal)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402

from algorover_backtest_core.discovery import resolve_strategy  # noqa: E402
from strategies.vwap_bb_ema_golden_dip_long import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Cls = strategy_module.VwapBbEmaGoldenDipLong
CfgCls = strategy_module.VwapBbEmaGoldenDipLongConfig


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
    descriptor = resolve_strategy("vwap_bb_ema_golden_dip_long",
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
    assert event["strategy_slug"] == "vwap-bb-ema-golden-dip-long"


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


def test_last_allowed_leg_succeeds_and_next_leg_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    assert _size(stub, gross=leg * (cfg.max_legs - 1)) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=leg * cfg.max_legs) is None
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


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CfgCls(**cfg)


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.5}, {"max_total_exposure_fraction": 1.2},
    {"max_legs": 3}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"leverage": 0.5},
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
    assert strategy.config.order_fraction * strategy.config.max_legs <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


class _Harness:
    """on_bar harness with a fake portfolio/cache."""

    def __init__(self, *, qty=0.0, avg=100.0, pending=False, record=True, signals=None):
        self.calls = []
        self.state = {"qty": qty, "pending": pending,
                      "signals": signals or {"initial_entry": False, "add_entry": False,
                                             "exit_cross": False}}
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
            portfolio=_Portfolio(), cache=_Cache(), _legs=0, _exit_pending=False,
            _advance=lambda bar, trade: state["signals"],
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


def test_add_leg_stops_at_source_limit():
    h = _Harness(qty=1.0, signals={"initial_entry": False, "add_entry": True, "exit_cross": False})
    h.stub._legs = 1
    h.bar(low=95.0)
    assert h.calls == [("enter", 100.0)] and h.stub._legs == 2
    h.calls.clear()
    h.bar(low=95.0)
    assert h.calls == []


def test_percent_stop_closes_reduce_only_and_latches_until_flat():
    h = _Harness(qty=1.0, signals={"initial_entry": True, "add_entry": True, "exit_cross": False})
    h.bar(low=90.0, close=91.0)
    assert h.calls == [("cancel",), ("close", True)] and h.stub._exit_pending
    h.calls.clear()
    h.bar(low=95.0)
    assert h.calls == [("cancel",), ("close", True)]
    h.state["qty"] = 0.0
    h.state["pending"] = True
    h.calls.clear()
    h.bar(low=95.0)
    assert h.calls == [("cancel",)] and h.stub._exit_pending
    h.state["pending"] = False
    h.calls.clear()
    h.bar(low=95.0)
    assert h.stub._exit_pending is False
    assert h.calls == [("cancel",), ("enter", 100.0)]


def test_restart_position_rebuilds_stop_from_avg_px_open_even_before_signals():
    h = _Harness(qty=1.0, avg=200.0)
    h.state["signals"] = None
    h.bar(low=181.0)
    assert h.calls == [] and h.stub._legs == 1
    h.bar(low=180.0)
    assert h.calls == [("cancel",), ("close", True)]


def test_net_position_without_strategy_record_is_closed():
    h = _Harness(qty=1.0, record=False)
    h.bar(low=99.0)
    assert h.calls == [("cancel",), ("close", True)]
