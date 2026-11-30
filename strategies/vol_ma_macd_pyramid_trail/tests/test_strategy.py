import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.vol_ma_macd_pyramid_trail import VolMaMacdPyramidTrail, VolMaMacdPyramidTrailConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 400:.2f}"),
        low=Price.from_str(f"{close - 400:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(4000),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = VolMaMacdPyramidTrailConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = VolMaMacdPyramidTrail(config)
        self.assertEqual(strategy.config.max_pyramid_positions, 3)

    def test_advance_synthetic_bars(self):
        config = VolMaMacdPyramidTrailConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = VolMaMacdPyramidTrail(config)
        price = 50000.0
        for i in range(40):
            price += (-1) ** i * 250
            strategy._advance(_bar(price, i + 1), trade=False)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from algorover_backtest_core.discovery import resolve_strategy  # noqa: E402
from strategies.vol_ma_macd_pyramid_trail import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Cls = strategy_module.VolMaMacdPyramidTrail
CfgCls = strategy_module.VolMaMacdPyramidTrailConfig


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


def test_discovery_resolves_package_exports():
    descriptor = resolve_strategy("vol_ma_macd_pyramid_trail",
                                  strategies_root=Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is Cls
    assert descriptor.config_cls is CfgCls


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=2.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=2.0))
    _event(capsys)
    assert one == pytest.approx(100000.0 * 1.0 * 0.1 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 2.0 * 0.1 / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "vol-ma-macd-pyramid-trail"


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
    cfg = stub.config
    base = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    prior = base * (1.0 + 2.0 / 3.0)
    last = _size(stub, 1.0 / 3.0, gross=prior)
    assert last == pytest.approx(base / 3.0 / 200.0, abs=0.01)
    assert _event(capsys)["event"] == "order_sizing.approved"
    envelope = cfg.initial_capital * cfg.max_equivalent_leverage
    assert _size(stub, 1.0 / 3.0, gross=envelope - base / 6.0) is None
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
    {"max_total_exposure_fraction": 0.15}, {"max_total_exposure_fraction": 1.2},
    {"max_pyramid_positions": 5}, {"trail_atr_mult": 0.05}, {"leverage": 0.5},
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
    assert profile["shorting_required"] is True and profile["benchmark_directionality"] == "long_short"
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(10000.0)
    assert strategy.config.order_fraction * 2 <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["trail_atr_mult"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


class _Harness:
    """on_bar harness with a fake portfolio/cache; sizing returns 1 unit."""

    def __init__(self, *, qty=0.0, avg=100.0, pending=False, signals=None, atr_ready=True):
        self.calls = []
        self.state = {"qty": qty, "pending": pending, "signals": signals}
        cfg = _config()
        state = self.state

        class _Portfolio:
            def is_net_long(self, _):
                return state["qty"] > 0

            def is_net_short(self, _):
                return state["qty"] < 0

        class _Cache:
            def positions_open(self, **_):
                return [SimpleNamespace(avg_px_open=avg)] if state["qty"] else []

            def orders_open(self, **_):
                return [1] if state["pending"] else []

            def orders_inflight(self, **_):
                return []

        stub = SimpleNamespace(
            id="S-1", config=cfg, instrument=object(), signal_bar_type=cfg.bar_type,
            portfolio=_Portfolio(), cache=_Cache(), _legs=0, _stop_price=0.0,
            _trail_distance=0.0, _exit_pending=False, _deferred_entry=None,
            _atr=SimpleNamespace(initialized=atr_ready, value=10.0),
            _advance=lambda bar, trade: state["signals"],
            cancel_all_orders=lambda i: self.calls.append(("cancel",)),
            close_all_positions=lambda i, reduce_only: self.calls.append(("close", reduce_only)),
            _qty=lambda price, scale=1.0: self.calls.append(("size", round(scale, 4))) or 1.0,
            order_factory=SimpleNamespace(market=lambda **kw: kw),
            submit_order=lambda order: self.calls.append(("submit", order["order_side"])),
        )
        for name in ("_latch_exit", "_has_pending", "_restore_stop", "_update_trail",
                     "_set_trail_stop", "_clear_cycle", "_maybe_pyramid", "_avg_entry",
                     "_reverse", "_open", "_is_flat", "_enter_leg", "on_position_closed"):
            setattr(stub, name, MethodType(getattr(Cls, name), stub))
        self.stub = stub

    def bar(self, *, high=101.0, low=99.0, close=100.0):
        bar = SimpleNamespace(bar_type=self.stub.config.bar_type,
                              high=SimpleNamespace(as_double=lambda: high),
                              low=SimpleNamespace(as_double=lambda: low),
                              close=SimpleNamespace(as_double=lambda: close))
        Cls.on_bar(self.stub, bar)


def test_first_leg_full_scale_and_adds_decrease_until_source_limit():
    h = _Harness(signals=(True, False))
    h.bar()
    assert h.calls == [("size", 1.0), ("submit", OrderSide.BUY)]
    assert h.stub._legs == 1 and h.stub._stop_price == pytest.approx(80.0)
    h.state["qty"] = 1.0
    h.calls.clear()
    h.bar(close=151.0, high=152.0, low=140.0)  # close > avg x 1.5 with signal: add
    assert h.calls == [("size", 0.6667), ("submit", OrderSide.BUY)]
    h.calls.clear()
    h.bar(close=152.0, high=153.0, low=150.0)
    assert h.calls == [("size", 0.3333), ("submit", OrderSide.BUY)]
    h.calls.clear()
    h.bar(close=153.0, high=154.0, low=151.0)
    assert h.calls == [] and h.stub._legs == 3


def test_reversal_closes_first_and_opens_only_when_flat():
    h = _Harness(qty=1.0, signals=(False, True))
    h.stub._legs, h.stub._stop_price, h.stub._trail_distance = 1, 50.0, 20.0
    h.bar()
    assert h.calls == [("close", True)]
    assert h.stub._deferred_entry == (OrderSide.SELL, 100.0)
    h.state["pending"] = True
    h.state["qty"] = 0.0
    h.stub.on_position_closed(SimpleNamespace(instrument_id=h.stub.config.instrument_id))
    assert h.calls == [("close", True)]  # still pending: no open
    h.stub._deferred_entry = (OrderSide.SELL, 100.0)
    h.state["pending"] = False
    h.stub.on_position_closed(SimpleNamespace(instrument_id=h.stub.config.instrument_id))
    assert h.calls == [("close", True), ("size", 1.0), ("submit", OrderSide.SELL)]


def test_trailing_stop_closes_reduce_only_and_latches_until_flat():
    h = _Harness(qty=1.0, signals=(True, False))
    h.stub._legs, h.stub._stop_price, h.stub._trail_distance = 1, 90.0, 20.0
    h.bar(low=89.0, close=95.0)
    assert h.calls == [("cancel",), ("close", True)] and h.stub._exit_pending
    h.calls.clear()
    h.bar()
    assert h.calls == [("cancel",), ("close", True)]
    h.state["qty"] = 0.0
    h.calls.clear()
    h.bar()
    assert h.stub._exit_pending is False
    assert h.calls == [("cancel",), ("size", 1.0), ("submit", OrderSide.BUY)]


def test_restart_rebuilds_trail_stop_from_avg_px_open():
    h = _Harness(qty=1.0, avg=200.0)
    h.bar(close=200.0, high=201.0, low=181.0)
    assert h.calls == [] and h.stub._stop_price == pytest.approx(180.0) and h.stub._legs == 1
    h.bar(close=190.0, high=191.0, low=179.0)
    assert h.calls == [("cancel",), ("close", True)]


def test_restart_without_atr_closes_via_latch():
    h = _Harness(qty=-1.0, atr_ready=False)
    h.bar()
    assert h.calls == [("cancel",), ("close", True)] and h.stub._exit_pending
