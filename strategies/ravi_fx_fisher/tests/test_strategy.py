import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ravi_fx_fisher import RaviFxFisher
from strategies.ravi_fx_fisher import RaviFxFisherConfig
from strategies.ravi_fx_fisher.strategy import RaviFxFisherSignal
from strategies.ravi_fx_fisher.strategy import WeightedMovingAverage


class RaviFxFisherTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = RaviFxFisherConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            source="close",
            fast_period=4,
            slow_period=49,
            trigger=0.07,
        )
        strategy = RaviFxFisher(config)
        self.assertEqual(strategy.config.fast_period, 4)
        self.assertEqual(strategy.config.slow_period, 49)
        self.assertEqual(strategy.config.trigger, 0.07)

    def test_weighted_moving_average_weights_latest_value_most(self) -> None:
        average = WeightedMovingAverage(3)
        for value in (1.0, 2.0, 4.0):
            average.update(value)
        self.assertAlmostEqual(average.value or 0.0, 17.0 / 6.0)

    def test_signal_direction_matches_rising_and_falling_prices(self) -> None:
        rising = RaviFxFisherSignal(fast_period=2, slow_period=4)
        falling = RaviFxFisherSignal(fast_period=2, slow_period=4)
        for close in (10.0, 11.0, 12.0, 13.0, 14.0):
            rising.update(source=close, high=close + 1.0, low=close - 1.0, close=close)
        for close in (14.0, 13.0, 12.0, 11.0, 10.0):
            falling.update(source=close, high=close + 1.0, low=close - 1.0, close=close)
        self.assertIsNotNone(rising.value)
        self.assertIsNotNone(falling.value)
        self.assertGreaterEqual(rising.value or 0.0, 0.0)
        self.assertLess(falling.value or 0.0, 0.0)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = RaviFxFisherConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            source=strategy_values["source"],
            fast_period=strategy_values["fast_period"],
            slow_period=strategy_values["slow_period"],
            trigger=strategy_values["trigger"],
            warmup_days=strategy_values["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days, config.slow_period)
        self.assertEqual(preset["backtest"]["markets"][0]["bar_type"], str(config.bar_type))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from algorover_backtest_core.discovery import resolve_strategy  # noqa: E402
from strategies.ravi_fx_fisher import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Cls = strategy_module.RaviFxFisher
CfgCls = strategy_module.RaviFxFisherConfig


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
        result = Cls._quantity(stub, 100.0, *args)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=10.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=10.0))
    _event(capsys)
    fraction = _preset()["strategy"]["order_fraction"]
    assert one == pytest.approx(100000.0 * 1.0 * fraction / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 2.0 * fraction / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "ravi-fx-fisher"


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


@pytest.mark.parametrize("overrides", [{"max_total_exposure_fraction": 0.2}, {"max_total_exposure_fraction": 1.2}, {"stop_loss_pct": 100.0}, {"stop_loss_pct": 0.05}, {"trigger": -1.0}])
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
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(30000.0)  # legacy notional_fraction 0.3 of 100000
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


def test_discovery_resolves_v3_package():
    descriptor = resolve_strategy("ravi_fx_fisher", strategies_root=Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is Cls
    assert descriptor.config_cls is CfgCls


def _flip_stub(*, long=False, short=False, pending=False, positions=None, value=None):
    calls = []
    st = {"flat": not (long or short), "pending": pending, "positions": positions or []}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), instrument=object(),
        _exit_pending=False, _deferred_entry=None,
        _signal=SimpleNamespace(value=value, update=lambda **kw: None),
        _source_value=lambda bar: 1.0,
        portfolio=SimpleNamespace(is_flat=lambda i: st["flat"], is_net_long=lambda i: long,
                                  is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry_order=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    stub._has_pending = lambda: st["pending"]
    for name in ("_latch_exit", "_stop_required", "on_position_closed", "_reverse"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, st


def _vbar(high, low, close):
    return SimpleNamespace(
        high=SimpleNamespace(as_double=lambda: high),
        low=SimpleNamespace(as_double=lambda: low),
        close=SimpleNamespace(as_double=lambda: close),
    )


def test_flat_signal_enters_and_pending_blocks():
    stub, calls, _ = _flip_stub(value=0.5)
    Cls._advance(stub, _vbar(101.0, 99.0, 100.0), trade=True)
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    stub, calls, _ = _flip_stub(value=-0.5, pending=True)
    Cls._advance(stub, _vbar(101.0, 99.0, 100.0), trade=True)
    assert calls == []


def test_reversal_closes_first_and_defers_the_new_side():
    stub, calls, _ = _flip_stub(long=True, value=-0.5, positions=[SimpleNamespace(avg_px_open=100.0)])
    Cls._advance(stub, _vbar(101.0, 99.0, 100.0), trade=True)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.0)


def test_deferred_reversal_opens_only_when_flat_with_nothing_pending():
    event = SimpleNamespace(instrument_id=INSTRUMENT)
    stub, calls, st = _flip_stub(long=True)
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    stub.on_position_closed(event)
    assert calls == [] and stub._deferred_entry is None
    st.update(flat=True, pending=True)
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    stub.on_position_closed(event)
    assert calls == []
    st["pending"] = False
    stub._exit_pending = True
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    stub.on_position_closed(event)
    assert calls == []
    stub._exit_pending = False
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    stub.on_position_closed(event)
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_stop_touch_latches_reduce_only_exit_until_flat():
    stub, calls, st = _flip_stub(long=True, value=0.5, positions=[SimpleNamespace(avg_px_open=100.0)])
    Cls._advance(stub, _vbar(101.0, 92.0, 93.0), trade=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    st.update(flat=True, pending=True)
    stub._latch_exit()
    assert stub._exit_pending is True
    st["pending"] = False
    stub._latch_exit()
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]
    stub, calls, _ = _flip_stub(short=True, value=-0.5, positions=[SimpleNamespace(avg_px_open=100.0)])
    Cls._advance(stub, _vbar(108.0, 99.0, 107.0), trade=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_stop_rebuilt_from_avg_px_open_or_closed():
    stub, calls, _ = _flip_stub(long=True, value=0.5)
    Cls._advance(stub, _vbar(101.0, 99.0, 100.0), trade=True)  # no position record: fail closed
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub, calls, _ = _flip_stub(long=True, value=0.5, positions=[SimpleNamespace(avg_px_open=100.0)])
    Cls._advance(stub, _vbar(101.0, 92.01, 95.0), trade=True)
    assert calls == []
    hit = strategy_module.stop_loss_hit
    assert hit(1, 100.0, 101.0, 92.0, 8.0) and not hit(1, 100.0, 101.0, 92.01, 8.0)
    assert hit(-1, 100.0, 108.0, 99.0, 8.0) and not hit(-1, 100.0, 107.99, 99.0, 8.0)
