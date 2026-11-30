import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.keltner_flexible_long import KeltnerFlexibleLong, KeltnerFlexibleLongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = KeltnerFlexibleLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = KeltnerFlexibleLong(config)
        self.assertEqual(strategy.config.trade_mode, "long_only")


import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402,F811
from nautilus_trader.model.enums import OrderSide  # noqa: E402,F811
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402,F811

from strategies.keltner_flexible_long import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.KeltnerFlexibleLong
CONFIG_CLS = strategy_module.KeltnerFlexibleLongConfig
SIZE_METHOD = "_qty"
SLUG = "keltner-flexible-long"
LEGACY_NOTIONAL = 0.3
INVALID = [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5},
           {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"trade_mode": "sideways"}]
STOP_PARAMS = ["stop_loss_pct"]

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


# --- Stop / latch / reversal behaviour (stubbed engine) -------------------------------

INSTRUMENT = "TEST-PERP.BINANCE"
BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = ["_stop_hit", "_latch_exit", "_is_flat", "_stage"]
STOP = _preset()["strategy"]["stop_loss_pct"]
# prior close/upper/lower = 99/100/90 so close 101 crosses the upper band, 89 the lower band.
CROSS_UP = {"close": 101.0, "upper": 100.0, "lower": 90.0}
CROSS_DOWN = {"close": 89.0, "upper": 100.0, "lower": 90.0}
NO_CROSS = {"close": 95.0, "upper": 100.0, "lower": 90.0}


def _market_bar(high, low):
    return SimpleNamespace(bar_type=BAR,
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low))


def _bar_stub(*, long=False, short=False, pending=False, state_=None, avg_px_open=100.0,
              open_positions=None, mode="long_only"):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short}
    prior_close = 91.0 if state_ is CROSS_DOWN else 99.0
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(), _trade_mode=mode,
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=STOP),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _prev_close=prior_close, _prev_upper=100.0, _prev_lower=90.0,
        _update=lambda bar: NO_CROSS if state_ is None else state_,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_long_only_crossover_entry_and_crossunder_exit_preserved():
    stub, calls, _ = _bar_stub(state_=CROSS_UP)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0))
    assert calls == [("enter", OrderSide.BUY, 101.0)]
    stub, calls, _ = _bar_stub(long=True, state_=CROSS_DOWN, avg_px_open=95.0)
    Strategy.on_bar(stub, _market_bar(95.0, 89.0))
    assert calls == [("close", INSTRUMENT, True)]


def test_long_only_never_opens_short():
    stub, calls, _ = _bar_stub(state_=CROSS_DOWN)
    Strategy.on_bar(stub, _market_bar(95.0, 89.0))
    assert not calls


def test_both_mode_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, state_=CROSS_UP, mode="both")
    Strategy.on_bar(stub, _market_bar(101.0, 99.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"], state["short"] = [], False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, state_=CROSS_DOWN, mode="both", avg_px_open=95.0)
    Strategy.on_bar(stub, _market_bar(95.0, 89.0))
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls)
    stub2, calls2, state2 = _bar_stub(long=True, state_=CROSS_DOWN, mode="both", avg_px_open=95.0)
    Strategy.on_bar(stub2, _market_bar(95.0, 89.0))
    state2["positions"], state2["long"] = [], False
    stub2._has_pending = lambda: True
    Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls2)


def test_long_stop_from_actual_average_entry_latches_without_entry():
    level = 100.0 * (100.0 - STOP) / 100.0
    stub, calls, _ = _bar_stub(long=True)
    Strategy.on_bar(stub, _market_bar(100.0, level + 0.01))
    assert not calls
    stub, calls, _ = _bar_stub(long=True, state_=CROSS_UP)
    Strategy.on_bar(stub, _market_bar(100.0, level))
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert not _entries(calls) and stub._exit_pending is True


def test_short_stop_from_actual_average_entry():
    level = 100.0 * (100.0 + STOP) / 100.0
    stub, calls, _ = _bar_stub(short=True, mode="short_only")
    Strategy.on_bar(stub, _market_bar(level - 0.01, 95.0))
    assert not calls
    Strategy.on_bar(stub, _market_bar(level, 95.0))
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(100.0, 99.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True
    stub, calls, _ = _bar_stub(short=True, avg_px_open=0.0, mode="both")
    Strategy.on_bar(stub, _market_bar(100.0, 99.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, state_=CROSS_UP)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(101.0, 99.0))
    assert stub._exit_pending is True and not _entries(calls)
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(101.0, 99.0))
    assert stub._exit_pending is False


def test_same_side_signal_does_not_add_exposure():
    stub, calls, _ = _bar_stub(long=True, state_=CROSS_UP)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0))
    assert not calls


if __name__ == "__main__":
    unittest.main()
