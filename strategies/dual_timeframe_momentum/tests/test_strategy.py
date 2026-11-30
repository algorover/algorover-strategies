import ast
import json
import unittest
from types import MethodType
from unittest.mock import patch

import pytest
from pathlib import Path
from types import SimpleNamespace

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_timeframe_momentum import DualTimeframeMomentum
from strategies.dual_timeframe_momentum import DualTimeframeMomentumConfig
from strategies.dual_timeframe_momentum.strategy import _signal_state
from strategies.dual_timeframe_momentum.strategy import _source_value
from strategies.dual_timeframe_momentum import strategy as strategy_module


def _price(value: float):
    return SimpleNamespace(as_double=lambda: value)


def _bar(hour: int, open_: float, high: float, low: float, close: float):
    return SimpleNamespace(
        ts_event=hour * 3_600_000_000_000,
        open=_price(open_),
        high=_price(high),
        low=_price(low),
        close=_price(close),
    )


class DualTimeframeMomentumTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualTimeframeMomentumConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ma_period=20,
            high_timeframe_hours=4,
            pivot_left=5,
            pivot_right=2,
            source="close",
            order_fraction=0.25,
            warmup_days=2,
        )
        strategy = DualTimeframeMomentum(config)
        self.assertEqual(strategy.config.ma_period, 20)
        self.assertEqual(strategy.config.high_timeframe_hours, 4)
        self.assertEqual(strategy.config.pivot_left, 5)
        self.assertEqual(strategy.config.pivot_right, 2)

    def test_signal_preserves_long_and_close_conditions(self):
        rising_with_low = [8.0, 7.0, 6.0, 5.0, 4.0, 1.0, 3.0, 5.0]
        trend, pivot_low, pivot_high = _signal_state(rising_with_low, 3, 5, 2)
        self.assertEqual(trend, 1)
        self.assertTrue(pivot_low)
        self.assertFalse(pivot_high)

        falling_with_high = [1.0, 2.0, 3.0, 4.0, 5.0, 9.0, 7.0, 5.0]
        trend, pivot_low, pivot_high = _signal_state(falling_with_high, 3, 5, 2)
        self.assertEqual(trend, -1)
        self.assertFalse(pivot_low)
        self.assertTrue(pivot_high)

    def test_supported_source_formulas(self):
        self.assertEqual(_source_value(1.0, 5.0, 3.0, 4.0, "close"), 4.0)
        self.assertEqual(_source_value(1.0, 5.0, 3.0, 4.0, "hl2"), 4.0)
        self.assertEqual(_source_value(1.0, 5.0, 3.0, 4.0, "ohlc4"), 3.25)

    def test_confirmed_higher_value_repeats_on_source_bars(self):
        config = DualTimeframeMomentumConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = DualTimeframeMomentum(config)
        for hour in range(1, 4):
            self.assertEqual(strategy._update_signal(_bar(hour, hour - 1, hour, hour - 1, hour)), (0, False, False))
        strategy._update_signal(_bar(4, 3.0, 4.0, 3.0, 4.0))
        self.assertEqual(list(strategy._higher_values), [4.0])
        strategy._update_signal(_bar(5, 4.0, 5.0, 4.0, 5.0))
        self.assertEqual(list(strategy._higher_values), [4.0, 4.0])

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = DualTimeframeMomentumConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            ma_period=strategy_data["ma_period"],
            high_timeframe_hours=strategy_data["high_timeframe_hours"],
            pivot_left=strategy_data["pivot_left"],
            pivot_right=strategy_data["pivot_right"],
            source=strategy_data["source"],
            order_fraction=strategy_data["order_fraction"],
            warmup_days=strategy_data["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.warmup_days * 24, config.ma_period)

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "dual_timeframe_momentum", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualTimeframeMomentum)
        self.assertIs(descriptor.config_cls, DualTimeframeMomentumConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
SIGNAL_BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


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
        result = DualTimeframeMomentum._quantity(stub, 100.0)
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
    assert one == pytest.approx(1000.0 * 1.0 * 0.25 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dual-timeframe-momentum"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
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


def _bar_stub(*, long=False, pending=False, signal=(0, False, False), avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _update_signal=lambda bar: signal,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(DualTimeframeMomentum, name), stub))
    return stub, calls, state


def _market_bar(open_, high, low, close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, open=_price(open_), high=_price(high),
                           low=_price(low), close=_price(close))


def test_signal_entry_and_exit_paths():
    stub, calls, _ = _bar_stub(signal=(1, True, False))
    DualTimeframeMomentum.on_bar(stub, _market_bar(100.0, 101.0, 99.0, 100.5))
    assert calls == [("enter", 100.0)]
    stub2, calls2, _ = _bar_stub(long=True, signal=(-1, False, True))
    DualTimeframeMomentum.on_bar(stub2, _market_bar(100.0, 101.0, 99.0, 100.5))
    assert calls2 == [("close", INSTRUMENT, True)]


def test_stop_loss_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, signal=(1, True, False), avg_px_open=100.0)
    DualTimeframeMomentum.on_bar(stub, _market_bar(95.0, 96.0, 90.01, 91.0))
    assert calls == []
    DualTimeframeMomentum.on_bar(stub, _market_bar(95.0, 96.0, 90.0, 91.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    DualTimeframeMomentum.on_bar(stub, _market_bar(100.0, 101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signal=(1, True, False))
    stub._exit_pending = True
    DualTimeframeMomentum.on_bar(stub, _market_bar(100.0, 101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    DualTimeframeMomentum.on_bar(stub, _market_bar(100.0, 101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_no_entry_while_long_or_pending():
    stub, calls, _ = _bar_stub(long=True, signal=(1, True, False))
    DualTimeframeMomentum.on_bar(stub, _market_bar(100.0, 101.0, 99.0, 100.0))
    stub2, calls2, _ = _bar_stub(pending=True, signal=(1, True, False))
    DualTimeframeMomentum.on_bar(stub2, _market_bar(100.0, 101.0, 99.0, 100.0))
    assert calls == [] and calls2 == []


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualTimeframeMomentumConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.25},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"source": "median"},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualTimeframeMomentum(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualTimeframeMomentum(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.25)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
