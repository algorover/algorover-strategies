import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.moving_average_ribbon_trend_strategy import (
    MovingAverageRibbonTrendStrategy,
    MovingAverageRibbonTrendStrategyConfig,
)
from strategies.moving_average_ribbon_trend_strategy.strategy import _RibbonSignalState


class MovingAverageRibbonTrendStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = MovingAverageRibbonTrendStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = MovingAverageRibbonTrendStrategy(config)
        self.assertEqual(config.ma_length, 20)
        self.assertEqual(config.price_source, "ohlc4")
        self.assertEqual(config.order_fraction, 1.0)
        self.assertEqual(config.stop_loss_pct, 10.0)
        self.assertIsInstance(strategy, MovingAverageRibbonTrendStrategy)

    def test_signal_uses_prior_sma_channel(self):
        state = _RibbonSignalState(5)
        for value in range(1, 10):
            self.assertIsNone(state.update(float(value), float(value)))
        self.assertEqual(state.update(100.0, 100.0), 1)

    def test_signal_detects_short_breakout(self):
        state = _RibbonSignalState(5)
        for value in range(10, 1, -1):
            self.assertIsNone(state.update(float(value), float(value)))
        self.assertEqual(state.update(0.0, 0.0), -1)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = MovingAverageRibbonTrendStrategyConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            ma_length=values["ma_length"],
            price_source=values["price_source"],
            stop_loss_pct=values["stop_loss_pct"],
            initial_capital=values["initial_capital"],
            leverage=values["leverage"],
            order_fraction=values["order_fraction"],
            max_equivalent_leverage=values["max_equivalent_leverage"],
            max_total_exposure_fraction=values["max_total_exposure_fraction"],
            warmup_days=values["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.ma_length, 0)
        self.assertGreater(config.warmup_days, 0)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.moving_average_ribbon_trend_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
Cls = strategy_module.MovingAverageRibbonTrendStrategy
CfgCls = strategy_module.MovingAverageRibbonTrendStrategyConfig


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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=2.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=2.0))
    _event(capsys)
    assert one == pytest.approx(100000.0 * 1.0 * _preset()["strategy"]["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2.0 * one, abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "moving-average-ribbon-trend-strategy"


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


@pytest.mark.parametrize("overrides", [{"max_total_exposure_fraction": 0.5}, {"max_total_exposure_fraction": 1.2}, {"stop_loss_pct": 100.0}, {"stop_loss_pct": 0.05}, {"price_source": "vwap"}, {"ma_length": 4}])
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
    # Legacy account-balance notional_fraction 1.0 at the original venue leverage 1.
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(95000.0)  # Current recommended preset budget.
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


def test_stop_loss_hit_uses_scaled_boundaries():
    stop_loss_hit = strategy_module.stop_loss_hit
    assert stop_loss_hit(1, 90.0, 95.0, 100.0, 10.0)
    assert not stop_loss_hit(1, 90.01, 95.0, 100.0, 10.0)
    assert stop_loss_hit(-1, 100.0, 110.0, 100.0, 10.0)
    assert not stop_loss_hit(-1, 100.0, 109.99, 100.0, 10.0)


def _bar_stub(*, side=0, pending=False, signal=1, avg_px_open=100.0, positions=None):
    calls = []
    state = {"side": side, "pending": pending, "signal": signal,
             "positions": ([SimpleNamespace(avg_px_open=avg_px_open)] if side else [])
             if positions is None else positions}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), instrument=object(), signal_bar_type="BT",
        _exit_pending=False, _deferred_entry=None,
        portfolio=SimpleNamespace(is_net_long=lambda i: state["side"] > 0,
                                  is_net_short=lambda i: state["side"] < 0),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _advance=lambda bar: state["signal"],
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda s, price: calls.append(("enter", s, price)),
    )
    for name in ("_latch_exit", "_average_entry", "_stop_triggered", "_reverse"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, state


def _bar(high, low, close):
    return SimpleNamespace(bar_type="BT",
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_breakout_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(signal=-1)
    Cls.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_same_direction_signal_does_not_pyramid():
    stub, calls, _ = _bar_stub(side=1, signal=1)
    Cls.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert calls == []


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(side=1, signal=-1)
    Cls.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.0)
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    state.update(side=0, pending=True)
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    state["pending"] = False
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, 100.0)


def test_stop_touch_closes_reduce_only_and_latches_until_flat():
    stub, calls, state = _bar_stub(side=1, signal=0)
    Cls.on_bar(stub, _bar(100.0, 90.01, 95.0))
    assert calls == []
    Cls.on_bar(stub, _bar(100.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state.update(side=0, positions=[], pending=True, signal=1)
    Cls.on_bar(stub, _bar(96.0, 95.0, 95.5))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    Cls.on_bar(stub, _bar(96.0, 95.0, 95.5))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 95.5)


def test_short_stop_touch_closes():
    stub, calls, _ = _bar_stub(side=-1, signal=0)
    Cls.on_bar(stub, _bar(110.0, 100.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_position_record_is_closed():
    stub, calls, _ = _bar_stub(side=1, positions=[], signal=0)
    Cls.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
