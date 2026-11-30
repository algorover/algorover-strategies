import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.volatility_range_breakout.strategy import VolatilityRangeBreakoutConfig
from strategies.volatility_range_breakout.strategy import VolatilityRangeSignalModel


class VolatilityRangeSignalModelTest(unittest.TestCase):
    def test_source_defaults_are_representable(self) -> None:
        config = VolatilityRangeBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
        )

        self.assertEqual(config.average_length, 100)
        self.assertEqual(config.volatility_length, 100)
        self.assertEqual(config.volatility_source, "close")
        self.assertEqual(config.exit_source, "close")
        self.assertEqual(config.exit_type, "Volatility MA")
        self.assertEqual(config.max_pyramiding, 20)

    def test_breakout_and_center_line_exit_signals(self) -> None:
        model = VolatilityRangeSignalModel(average_length=2, volatility_length=2)

        self.assertFalse(model.update(10.0, 10.0, 10.0, 10.0).long_entry)
        self.assertFalse(model.update(11.0, 11.0, 11.0, 11.0).long_entry)
        self.assertFalse(model.update(10.0, 10.0, 10.0, 10.0).long_entry)
        long_signal = model.update(11.0, 15.0, 10.0, 11.0)
        self.assertTrue(long_signal.long_entry)
        long_exit = model.update(9.0, 9.0, 8.0, 9.0)
        self.assertTrue(long_exit.long_exit)

    def test_range_crossover_short_signals(self) -> None:
        model = VolatilityRangeSignalModel(
            average_length=2,
            volatility_length=2,
            exit_type="Range Crossover",
        )

        model.update(10.0, 10.0, 10.0, 10.0)
        model.update(9.0, 9.0, 9.0, 9.0)
        model.update(10.0, 10.0, 10.0, 10.0)
        short_signal = model.update(9.0, 10.0, 5.0, 9.0)
        self.assertTrue(short_signal.short_entry)

    def test_custom_weighted_average_matches_source_constant_weight(self) -> None:
        model = VolatilityRangeSignalModel(average_length=2, volatility_length=1)
        model.update(10.0, 10.0, 10.0, 10.0)
        model.update(10.0, 10.0, 10.0, 10.0)
        signal = model.update(11.0, 12.0, 10.0, 11.0)

        self.assertFalse(signal.long_entry)


class DefaultPresetTest(unittest.TestCase):
    def test_default_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]

        config = VolatilityRangeBreakoutConfig(**strategy)
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24 * 60 // 5, 200)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from algorover_backtest_core.discovery import resolve_strategy  # noqa: E402
from strategies.volatility_range_breakout import strategy as strategy_module  # noqa: E402
from strategies.volatility_range_breakout.strategy import VolatilityRangeSignals  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Cls = strategy_module.VolatilityRangeBreakout
CfgCls = strategy_module.VolatilityRangeBreakoutConfig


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
    descriptor = resolve_strategy("volatility_range_breakout",
                                  strategies_root=Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is Cls
    assert descriptor.config_cls is CfgCls


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=2.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=2.0))
    _event(capsys)
    assert one == pytest.approx(10000.0 * 1.0 * 0.0061146 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(10000.0 * 2.0 * 0.0061146 / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "volatility-range-breakout"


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
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    assert _size(stub, gross=leg * (cfg.max_pyramiding - 1)) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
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


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CfgCls(**cfg)


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.1}, {"max_total_exposure_fraction": 1.2},
    {"max_pyramiding": 30}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"leverage": 0.5},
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
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True and profile["benchmark_directionality"] == "long_short"
    # Legacy fixed trade_size 1 HYPE at the 2026-05-22..2026-08-20 median daily close 61.146.
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(61.146)
    assert notional >= 5.0  # venue minimum notional
    assert strategy.config.order_fraction * strategy.config.max_pyramiding <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


class _Harness:
    """on_bar harness with a fake portfolio/cache; sizing returns 1 unit."""

    def __init__(self, *, qty=0.0, avg=100.0, pending=False, record=True, signals=None):
        self.calls = []
        self.state = {"qty": qty, "pending": pending, "signals": signals or VolatilityRangeSignals()}
        cfg = _config()
        state = self.state

        class _Portfolio:
            def is_net_long(self, _):
                return state["qty"] > 0

            def is_net_short(self, _):
                return state["qty"] < 0

        class _Cache:
            def positions_open(self, **_):
                return [SimpleNamespace(avg_px_open=avg)] if state["qty"] and record else []

            def orders_open(self, **_):
                return [1] if state["pending"] else []

            def orders_inflight(self, **_):
                return []

        stub = SimpleNamespace(
            id="S-1", config=cfg, instrument=object(), signal_bar_type=cfg.bar_type,
            portfolio=_Portfolio(), cache=_Cache(), _same_side_entries=0,
            _exit_pending=False, _deferred_entry=None,
            _update_model=lambda bar: state["signals"],
            cancel_all_orders=lambda i: self.calls.append(("cancel",)),
            close_all_positions=lambda i, reduce_only: self.calls.append(("close", reduce_only)),
            _qty=lambda price: self.calls.append(("size", price)) or 1.0,
            order_factory=SimpleNamespace(market=lambda **kw: kw),
            submit_order=lambda order: self.calls.append(("submit", order["order_side"])),
        )
        for name in ("_latch_exit", "_has_pending", "_stop_hit", "_is_flat", "_enter",
                     "on_position_closed"):
            setattr(stub, name, MethodType(getattr(Cls, name), stub))
        self.stub = stub

    def bar(self, *, high=101.0, low=99.0, close=100.0):
        bar = SimpleNamespace(bar_type=self.stub.config.bar_type,
                              high=SimpleNamespace(as_double=lambda: high),
                              low=SimpleNamespace(as_double=lambda: low),
                              close=SimpleNamespace(as_double=lambda: close))
        Cls.on_bar(self.stub, bar)


def test_same_side_legs_stop_at_source_limit():
    h = _Harness(qty=1.0, signals=VolatilityRangeSignals(long_entry=True))
    h.stub._same_side_entries = 19
    h.bar()
    assert h.calls == [("size", 100.0), ("submit", OrderSide.BUY)]
    h.calls.clear()
    h.bar()
    assert h.calls == [] and h.stub._same_side_entries == 20


def test_reversal_closes_first_and_opens_only_when_flat():
    h = _Harness(qty=1.0, signals=VolatilityRangeSignals(short_entry=True))
    h.stub._same_side_entries = 3
    h.bar()
    assert h.calls == [("close", True)] and h.stub._deferred_entry == (OrderSide.SELL, 100.0)
    event = SimpleNamespace(instrument_id=h.stub.config.instrument_id)
    h.stub.on_position_closed(event)  # position still open: no open
    assert h.calls == [("close", True)]
    h.stub._deferred_entry = (OrderSide.SELL, 100.0)
    h.state["qty"] = 0.0
    h.stub.on_position_closed(event)
    assert h.calls == [("close", True), ("size", 100.0), ("submit", OrderSide.SELL)]


@pytest.mark.parametrize("qty,high,low", [(1.0, 101.0, 95.0), (-1.0, 105.0, 99.0)])
def test_percent_stop_closes_reduce_only_and_latches_until_flat(qty, high, low):
    h = _Harness(qty=qty, signals=VolatilityRangeSignals(long_entry=True, short_entry=True))
    h.bar(high=high, low=low)
    assert h.calls == [("cancel",), ("close", True)] and h.stub._exit_pending
    h.calls.clear()
    h.bar()
    assert h.calls == [("cancel",), ("close", True)]
    h.state["qty"] = 0.0
    h.state["pending"] = True
    h.calls.clear()
    h.bar()
    assert h.calls == [("cancel",)] and h.stub._exit_pending


def test_stop_not_hit_inside_distance():
    h = _Harness(qty=-1.0)
    h.bar(high=104.99, low=99.0)
    assert h.calls == []


def test_restart_position_rebuilds_stop_from_avg_px_open():
    h = _Harness(qty=1.0, avg=200.0)
    h.bar(high=201.0, low=191.0, close=195.0)
    assert h.calls == [] and h.stub._same_side_entries == 1
    h.bar(high=201.0, low=190.0, close=195.0)
    assert h.calls == [("cancel",), ("close", True)]


def test_net_position_without_strategy_record_is_closed():
    h = _Harness(qty=1.0, record=False)
    h.bar()
    assert h.calls == [("cancel",), ("close", True)]
