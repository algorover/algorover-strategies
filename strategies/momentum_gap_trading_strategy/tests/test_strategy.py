from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.momentum_gap_trading_strategy.strategy import MomentumGapTradingStrategy
from strategies.momentum_gap_trading_strategy.strategy import MomentumGapTradingStrategyConfig
from strategies.momentum_gap_trading_strategy.strategy import PositionState
from strategies.momentum_gap_trading_strategy.strategy import TradeAction
from strategies.momentum_gap_trading_strategy.strategy import _GapMomentumState
from strategies.momentum_gap_trading_strategy.strategy import decide_action


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def make_config(**overrides) -> MomentumGapTradingStrategyConfig:
    """Build explicit FMZ defaults without coupling the preset to source defaults."""
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "period": 40,
        "signal_period": 20,
        "long_only": True,
        "initial_capital": 100000.0,
        "order_fraction": 0.02,
        "max_total_exposure_fraction": 0.03,
        "warmup_days": 61,
    }
    values.update(overrides)
    return MomentumGapTradingStrategyConfig(**values)


class MomentumGapTradingStrategyTests(unittest.TestCase):
    def test_explicit_fmz_defaults_construct(self) -> None:
        config = make_config()
        strategy = MomentumGapTradingStrategy(config)

        self.assertEqual(config.period, 40)
        self.assertEqual(config.signal_period, 20)
        self.assertTrue(config.long_only)
        self.assertIsInstance(strategy, MomentumGapTradingStrategy)

    def test_gap_ratio_and_signal_slope_match_source_formulas(self) -> None:
        state = _GapMomentumState(period=2, signal_period=2)
        snapshots = [
            state.update_values(open_=100.0, close=100.0),
            state.update_values(open_=110.0, close=105.0),
            state.update_values(open_=95.0, close=90.0),
            state.update_values(open_=100.0, close=110.0),
            state.update_values(open_=120.0, close=115.0),
            state.update_values(open_=100.0, close=100.0),
            state.update_values(open_=130.0, close=125.0),
        ]

        self.assertAlmostEqual(snapshots[2].gap_ratio, 100.0)
        self.assertAlmostEqual(snapshots[3].signal, 100.0)
        self.assertEqual(snapshots[3].direction, 0)
        self.assertAlmostEqual(snapshots[4].gap_ratio, 1.0)
        self.assertAlmostEqual(snapshots[4].signal, 50.5)
        self.assertEqual(snapshots[4].direction, -1)
        self.assertEqual(snapshots[6].direction, 1)

    def test_position_lifecycle_preserves_long_only_default(self) -> None:
        self.assertIs(
            decide_action(direction=1, position=PositionState.FLAT, long_only=True),
            TradeAction.ENTER_LONG,
        )
        self.assertIs(
            decide_action(direction=-1, position=PositionState.LONG, long_only=True),
            TradeAction.EXIT_LONG,
        )
        self.assertIs(
            decide_action(direction=-1, position=PositionState.FLAT, long_only=True),
            TradeAction.NONE,
        )

    def test_optional_short_mode_only_reverses_an_existing_long(self) -> None:
        self.assertIs(
            decide_action(direction=-1, position=PositionState.LONG, long_only=False),
            TradeAction.REVERSE_SHORT,
        )
        self.assertIs(
            decide_action(direction=-1, position=PositionState.FLAT, long_only=False),
            TradeAction.NONE,
        )
        self.assertIs(
            decide_action(direction=1, position=PositionState.SHORT, long_only=False),
            TradeAction.NONE,
        )

    def test_insufficient_warmup_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            MomentumGapTradingStrategy(make_config(warmup_days=60))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        values = dict(preset["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = MomentumGapTradingStrategyConfig(**values)

        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreater(config.period, 0)
        self.assertGreater(config.signal_period, 0)
        self.assertGreater(config.order_fraction, 0.0)
        self.assertGreater(config.warmup_days, 0)
        self.assertIsInstance(MomentumGapTradingStrategy(config), MomentumGapTradingStrategy)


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

from strategies.momentum_gap_trading_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = strategy_module.MomentumGapTradingStrategy
SLUG = "momentum-gap-trading-strategy"
V3_INSTRUMENT = "ETHUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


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
        result = CLS._qty(stub, 100.0)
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
    cfg = _preset()["strategy"]
    assert one == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    return strategy_module.MomentumGapTradingStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction == pytest.approx(1.0 * 1860.175 / (100000.0 * 1.0))
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}




def _bar_stub(*, long=False, short=False, pending=False, direction=0, long_only=True,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, _instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_pct=5.0, long_only=long_only),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, last_signal=None,
        _advance=lambda bar: SimpleNamespace(direction=direction),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_execute"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=V3_BAR, high=value(high), low=value(low), close=value(close),
                           open=value(close), volume=value(1.0), ts_event=0)


def test_rising_signal_enters_long_when_flat():
    stub, calls, _ = _bar_stub(direction=1)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_falling_signal_exits_long_reduce_only_when_long_only():
    stub, calls, _ = _bar_stub(long=True, direction=-1)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)] and stub._deferred_entry is None


def test_short_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(long=True, direction=-1, long_only=False)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.0)
    state["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, 100.0)


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, direction=-1, long_only=False)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, direction=-1, long_only=False)
    CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_stop_loss_boundary_from_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(101.0, 95.01, 96.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_reversal_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, long_only=False, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(104.99, 99.0, 100.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(105.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_short_while_long_only_is_closed_not_held():
    stub, calls, _ = _bar_stub(short=True, direction=1)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_restart_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_position_stop_rebuilt_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    CLS.on_bar(stub, _market_bar(201.0, 190.01, 195.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(201.0, 190.0, 195.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, direction=1)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_held_long_does_not_add():
    stub, calls, _ = _bar_stub(long=True, direction=1)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
