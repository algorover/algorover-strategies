import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.donchian_lwti_volume_breakout import (
    DonchianLwtiVolumeBreakout,
    DonchianLwtiVolumeBreakoutConfig,
)
from strategies.donchian_lwti_volume_breakout.strategy import _SignalEngine


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DonchianLwtiVolumeBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            use_donchian=True,
            donchian_length=96,
            use_lwti=True,
            lwti_period=25,
            smooth_lwti=False,
            lwti_smoothing_type="SMA",
            lwti_smoothing_period=20,
            use_volume=True,
            volume_ma_period=30,
            use_stop_loss=True,
            use_take_profit=True,
            risk_reward=2.0,
        )
        strategy = DonchianLwtiVolumeBreakout(config)
        self.assertEqual(strategy.config.donchian_length, 96)
        self.assertEqual(strategy.config.lwti_period, 25)
        self.assertEqual(strategy.config.risk_reward, 2.0)

    def test_signal_direction_and_trade_counter_rearm(self):
        engine = _SignalEngine(
            donchian_length=2,
            lwti_period=1,
            smooth_lwti=False,
            lwti_smoothing_type="SMA",
            lwti_smoothing_period=1,
            volume_ma_period=2,
            use_donchian=True,
            use_lwti=True,
            use_volume=True,
        )
        self.assertIsNone(engine.update(high=10, low=8, close=9, volume=10, in_position=False))
        neutral = engine.update(high=11, low=9, close=10, volume=10, in_position=False)
        self.assertIsNotNone(neutral)
        breakout = engine.update(high=13, low=10, close=12, volume=20, in_position=False)
        self.assertTrue(breakout.long_entry)
        engine.update(high=14, low=11, close=13, volume=20, in_position=True)
        self.assertEqual(engine.trade_counter, 1)
        crossed = engine.update(high=13, low=8, close=9, volume=20, in_position=False)
        self.assertTrue(crossed.basis_crossed)
        self.assertEqual(engine.trade_counter, 0)

    def test_short_signal_uses_red_lwti(self):
        engine = _SignalEngine(
            donchian_length=2,
            lwti_period=1,
            smooth_lwti=False,
            lwti_smoothing_type="SMA",
            lwti_smoothing_period=1,
            volume_ma_period=2,
            use_donchian=True,
            use_lwti=True,
            use_volume=True,
        )
        engine.update(high=12, low=10, close=11, volume=10, in_position=False)
        engine.update(high=11, low=9, close=10, volume=10, in_position=False)
        breakdown = engine.update(high=10, low=7, close=8, volume=20, in_position=False)
        self.assertTrue(breakdown.short_entry)
        self.assertFalse(breakdown.long_entry)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        instrument = InstrumentId.from_str(strategy["instrument_id"])
        bar_type = BarType.from_str(strategy["bar_type"])
        config = DonchianLwtiVolumeBreakoutConfig(
            **{
                **strategy,
                "instrument_id": instrument,
                "bar_type": bar_type,
            },
        )
        self.assertEqual(bar_type.instrument_id, instrument)
        self.assertGreater(config.warmup_days, 0)
        self.assertGreater(config.order_fraction, 0.0)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "donchian_lwti_volume_breakout",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DonchianLwtiVolumeBreakout)
        self.assertIs(descriptor.config_cls, DonchianLwtiVolumeBreakoutConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _v3_ast
import json as _v3_json
from pathlib import Path as _V3Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType as _V3BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId

from strategies.donchian_lwti_volume_breakout import strategy as strategy_module
from strategies.donchian_lwti_volume_breakout.strategy import DonchianLwtiVolumeBreakout, DonchianLwtiVolumeBreakoutConfig

PACKAGE = _V3Path(__file__).resolve().parents[1]
SLUG = "donchian-lwti-volume-breakout"


def _preset() -> dict:
    return _v3_json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return _v3_json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = DonchianLwtiVolumeBreakout._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _v3_json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    base = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = base["initial_capital"] * base["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _v3_ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Call)
             and isinstance(n.func, _v3_ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _V3InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _V3BarType.from_str(cfg["bar_type"])
    return DonchianLwtiVolumeBreakoutConfig(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"lwti_smoothing_type": "HMA"}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DonchianLwtiVolumeBreakout(_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DonchianLwtiVolumeBreakout(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"]
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()


# --- V3 order-path behaviour --------------------------------------------------------

from strategies.donchian_lwti_volume_breakout.strategy import _SignalSnapshot

INSTRUMENT = "BTCUSDT-PERP.BINANCE"
SIGNAL_BAR = _V3BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
CLS = DonchianLwtiVolumeBreakout


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, snapshot=None, entry=None):
    calls = []
    state = {"pending": pending, "flat": not (long or short)}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, use_stop_loss=True,
                               use_take_profit=True, risk_reward=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short,
                                  is_flat=lambda i: state["flat"]),
        cache=SimpleNamespace(positions_open=lambda **kw: []),
        _exit_pending=False, _pending_side=None, _pending_basis=None,
        _entry_price=None if entry is None else entry[0],
        _entry_basis=None if entry is None else entry[1],
        _update_signals=lambda bar, in_position: snapshot,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda side, close, basis: calls.append(("enter", side, close)),
    )
    for name in ("_latch_exit", "_capture_fill", "_should_exit", "_clear_failed_entry"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def test_v3_stop_from_actual_fill_cancels_closes_reduce_only_and_latches():
    snap = _SignalSnapshot(basis=95.0, long_entry=False, short_entry=True, basis_crossed=False)
    stub, calls, _ = _bar_stub(long=True, snapshot=snap, entry=(100.0, 95.0))
    CLS.on_bar(stub, _market_bar(101.0, 94.9, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_basis_exit_without_known_fill_still_closes():
    snap = _SignalSnapshot(basis=100.0, long_entry=False, short_entry=False, basis_crossed=False)
    stub, calls, _ = _bar_stub(short=True, snapshot=snap)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_v3_no_entry_while_in_position_or_pending():
    snap = _SignalSnapshot(basis=90.0, long_entry=True, short_entry=False, basis_crossed=False)
    stub, calls, _ = _bar_stub(long=True, snapshot=snap, entry=(100.0, 90.0))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _bar_stub(pending=True, snapshot=snap)
    CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls == [] and calls2 == []


def test_v3_exit_latch_blocks_entry_until_flat_without_pending():
    snap = _SignalSnapshot(basis=90.0, long_entry=True, short_entry=False, basis_crossed=False)
    stub, calls, state = _bar_stub(pending=True, snapshot=snap)
    stub._exit_pending = True
    stub._pending_side = OrderSide.BUY
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and stub._pending_side is None
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


@pytest.mark.parametrize("record", [True, False])
def test_v3_restart_lost_entry_basis_latch_closes_without_entry(record):
    snap = _SignalSnapshot(basis=90.0, long_entry=True, short_entry=False, basis_crossed=False)
    stub, calls, _ = _bar_stub(long=True, snapshot=snap)
    stub.cache = SimpleNamespace(positions_open=lambda **kw:
                                 [SimpleNamespace(avg_px_open=100.0)] if record else [])
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls[-1] == ("close", INSTRUMENT, True)
    assert not [c for c in calls if c[0] == "enter"]


def test_v3_denied_entry_clears_pending_marker_once_flat():
    stub, _, state = _bar_stub()
    stub._pending_side, stub._pending_basis = OrderSide.BUY, 90.0
    CLS.on_order_denied(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert stub._pending_side is None and stub._pending_basis is None
    stub2, _, _ = _bar_stub(long=True)
    stub2._pending_side = OrderSide.BUY
    CLS.on_order_rejected(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert stub2._pending_side == OrderSide.BUY
