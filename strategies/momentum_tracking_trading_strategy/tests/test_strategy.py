import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.momentum_tracking_trading_strategy import (
    MomentumTrackingTradingStrategy,
    MomentumTrackingTradingStrategyConfig,
)
from strategies.momentum_tracking_trading_strategy.strategy import exit_distances, signal_side


class MomentumTrackingTradingStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = MomentumTrackingTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL",
            ),
            direction="Forward",
            anchor_hour=11,
            take_profit_pips=10,
            stop_loss_pips=10,
            ticks_per_ten_pips=100,
        )
        strategy = MomentumTrackingTradingStrategy(config)
        self.assertEqual(strategy.config.direction, "Forward")
        self.assertEqual(strategy.config.anchor_hour, 11)
        self.assertEqual(strategy.config.take_profit_pips, 10)
        self.assertEqual(strategy.config.stop_loss_pips, 10)
        self.assertEqual(strategy.config.ticks_per_ten_pips, 100)

    def test_signal_direction_matches_forward_and_inverse_modes(self) -> None:
        self.assertEqual(signal_side(100.0, 101.0, "Forward"), OrderSide.BUY)
        self.assertEqual(signal_side(100.0, 99.0, "Forward"), OrderSide.SELL)
        self.assertEqual(signal_side(100.0, 101.0, "Inverse"), OrderSide.SELL)
        self.assertEqual(signal_side(100.0, 99.0, "Inverse"), OrderSide.BUY)
        self.assertIsNone(signal_side(100.0, 100.0, "Forward"))

    def test_tick_modes_match_source_profit_and_loss_scaling(self) -> None:
        self.assertEqual(exit_distances(0.01, 10, 10, 100), (1.0, 1.0))
        self.assertEqual(exit_distances(0.01, 10, 10, 1000), (10.0, 10.0))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        values = preset["strategy"]
        config = MomentumTrackingTradingStrategyConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            direction=values["direction"],
            anchor_hour=values["anchor_hour"],
            take_profit_pips=values["take_profit_pips"],
            stop_loss_pips=values["stop_loss_pips"],
            ticks_per_ten_pips=values["ticks_per_ten_pips"],
            warmup_days=values["warmup_days"],
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.momentum_tracking_trading_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Cls = strategy_module.MomentumTrackingTradingStrategy
CfgCls = strategy_module.MomentumTrackingTradingStrategyConfig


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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=5.0, max_equivalent_leverage=5.0))
    _event(capsys)
    assert one == pytest.approx(100000.0 * 1.0 * 0.00061133 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 5.0 * 0.00061133 / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "momentum-tracking-trading-strategy"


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
    {"order_fraction": 0.001},
    {"max_total_exposure_fraction": 1.2},
    {"stop_loss_pips": 4},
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
    assert profile["shorting_required"] is True
    # Legacy 1 HYPE at the 2026-05-22..2026-08-20 median daily close 61.133.
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(61.133)
    assert notional >= 5.0  # venue minimum notional
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_pips", "take_profit_pips"):
        assert definitions[name]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def _bar_stub(*, side=0, pending=False, avg_px_open=100.0, positions=None, entry=None,
              entry_side=None, pending_side=None):
    calls = []
    state = {"side": side, "pending": pending,
             "positions": ([SimpleNamespace(avg_px_open=avg_px_open)] if side else [])
             if positions is None else positions}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), signal_bar_type="BT",
        instrument=SimpleNamespace(price_increment=SimpleNamespace(as_double=lambda: 0.01)),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["side"] == 1,
                                  is_net_short=lambda i: state["side"] == -1),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _entry_price=entry, _entry_side=entry_side, _pending_entry_side=pending_side,
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda s, price: calls.append(("enter", s, price)),
    )
    for name in ("_latch_exit", "_average_entry", "_capture_entry", "_exit_reached",
                 "_ensure_entry_reference", "_clear_entry"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, state


def _bar(open_, high, low, close):
    return SimpleNamespace(bar_type="BT",
                           open=SimpleNamespace(as_double=lambda: open_),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub()
    Cls.on_bar(stub, _bar(100.0, 100.2, 99.7, 99.8))
    assert calls == [("enter", OrderSide.SELL, 99.8)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    # Long entry 100.0; 5 pips x 10 ticks x 0.01 = 0.5 exits not touched.
    stub, calls, state = _bar_stub(side=1, entry=100.0, entry_side=OrderSide.BUY)
    Cls.on_bar(stub, _bar(100.0, 100.2, 99.7, 99.8))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 99.8)
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.SELL, 99.8)
    state.update(side=0, pending=True)
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.SELL, 99.8)
    state["pending"] = False
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, 99.8)


def test_tick_stop_closes_reduce_only_and_latches_until_flat():
    stub, calls, state = _bar_stub(side=1, entry=100.0, entry_side=OrderSide.BUY)
    Cls.on_bar(stub, _bar(100.0, 100.1, 99.5, 99.9))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state.update(side=0, positions=[], pending=True)
    Cls.on_bar(stub, _bar(99.0, 99.5, 98.5, 99.4))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    Cls.on_bar(stub, _bar(99.0, 99.5, 98.5, 99.4))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 99.4)


def test_restart_without_entry_reference_rebuilds_stop_from_average_entry():
    stub, calls, _ = _bar_stub(side=-1, avg_px_open=100.0)
    Cls.on_bar(stub, _bar(100.0, 100.4, 99.8, 99.9))
    assert stub._entry_price == 100.0 and stub._entry_side == OrderSide.SELL
    assert calls == []
    Cls.on_bar(stub, _bar(100.0, 100.5, 99.8, 99.9))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_position_record_is_closed():
    stub, calls, _ = _bar_stub(side=1, positions=[])
    Cls.on_bar(stub, _bar(100.0, 100.2, 99.9, 100.1))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
