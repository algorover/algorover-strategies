import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.high_5_trading_technique import (
    High5TradingTechnique,
    High5TradingTechniqueConfig,
)
from strategies.high_5_trading_technique.strategy import _entry_signal


class High5TradingTechniqueTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = High5TradingTechniqueConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            sma89_length=89,
            sma21_length=21,
            ema5_high_length=5,
            ema5_low_length=5,
            stop_loss_points=25,
            take_profit_points=25,
            warmup_days=8,
        )
        strategy = High5TradingTechnique(config)
        self.assertEqual(strategy.config.sma89_length, 89)
        self.assertEqual(strategy.config.take_profit_points, 25)

    def test_signal_direction_matches_source(self) -> None:
        self.assertEqual(
            _entry_signal(close=110, sma_slow=100, sma_fast=105, ema_high=108, ema_low=111),
            1,
        )
        self.assertEqual(
            _entry_signal(close=90, sma_slow=100, sma_fast=95, ema_high=89, ema_low=92),
            -1,
        )
        self.assertEqual(
            _entry_signal(close=103, sma_slow=100, sma_fast=105, ema_high=108, ema_low=104),
            0,
        )

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = High5TradingTechniqueConfig(**strategy_values)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertGreaterEqual(config.warmup_days * 12, config.sma89_length)


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402,F811
from nautilus_trader.model.enums import OrderSide  # noqa: E402,F811
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402,F811

from strategies.high_5_trading_technique import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.High5TradingTechnique
CONFIG_CLS = strategy_module.High5TradingTechniqueConfig
SIZE_METHOD = "_qty"
SLUG = "high-5-trading-technique"
LEGACY_NOTIONAL = 0.0372
INVALID = [{"order_fraction": 0.05}, {"stop_loss_points": 0.001},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_points"]

# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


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
        result = getattr(Strategy, SIZE_METHOD)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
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
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop_param in STOP_PARAMS:
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds






# --- Two-leg exits / reversal behaviour (stubbed engine) -----------------------------
INSTRUMENT = "TEST-PERP.BINANCE"
BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = ["_latch_exit", "_is_flat", "_stage", "_manage_exits", "_submit_reduction",
         "_sync_position", "_reset_trade_state"]


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, side=0, qty=2.0, pending=False, signal=0, avg_px_open=100.0):
    calls = []
    long, short = side == 1, side == -1
    position = SimpleNamespace(avg_px_open=avg_px_open, is_open=True, is_long=long,
                               quantity=qty)
    state = {"positions": [position] if side else [], "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR,
        instrument=SimpleNamespace(min_quantity=0.01, price_increment=SimpleNamespace(as_double=lambda: 0.01),
                                   make_qty=lambda raw, round_down=False: int(raw * 100) / 100),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_points=25.0,
                               take_profit_points=25.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("submit", order)),
        _exit_pending=False, _deferred_entry=None, _entry_price=None, _position_side=0,
        _first_leg_open=False, _second_leg_open=False, _trail_active=False, _best_price=None,
        _advance=lambda bar: signal,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda s, price: calls.append(("enter", s, price)) or True,
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_restart_rebuilds_stop_from_actual_average_entry():
    stub, calls, _ = _bar_stub(side=1, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    assert stub._entry_price == 100.0 and stub._first_leg_open and stub._second_leg_open
    assert not calls
    Strategy.on_bar(stub, _market_bar(101.0, 75.0, 80.0))
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and not _entries(calls)


def test_short_stop_latches_without_entry():
    stub, calls, _ = _bar_stub(side=-1, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(124.99, 100.0, 100.0))
    assert not calls
    stub._advance = lambda bar: 1  # an entry signal on the stop bar must not open
    Strategy.on_bar(stub, _market_bar(125.0, 100.0, 100.0))
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert not _entries(calls) and stub._deferred_entry is None


def test_first_leg_target_reduces_half_of_actual_position():
    # Second-leg trail activates but is not hit (low stays above best - trail distance).
    stub, calls, _ = _bar_stub(side=1, qty=3.0, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(125.0, 124.9, 125.0))
    submits = [c[1] for c in calls if c[0] == "submit"]
    assert len(submits) == 1
    assert submits[0]["quantity"] == 1.5 and submits[0]["reduce_only"] is True
    assert submits[0]["order_side"] == OrderSide.SELL
    assert stub._exit_pending is False and not _entries(calls)


def test_unsplittable_position_closes_through_latch():
    stub, calls, _ = _bar_stub(side=1, qty=0.01, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(125.0, 124.9, 125.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(side=-1, signal=1, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    state["positions"], state["short"] = [], False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_deferred_flip_not_opened_while_pending():
    stub, calls, state = _bar_stub(side=1, signal=-1)
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls)
    stub2, calls2, state2 = _bar_stub(side=1, signal=-1)
    Strategy.on_bar(stub2, _market_bar(100.0, 100.0, 100.0))
    state2["positions"], state2["long"] = [], False
    stub2._has_pending = lambda: True
    Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls2)


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signal=1)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and _entries(calls)[-1][1] == OrderSide.BUY


def test_same_side_signal_does_not_add_exposure():
    stub, calls, _ = _bar_stub(side=1, signal=1)
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    assert not calls
