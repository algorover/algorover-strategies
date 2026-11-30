import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_stochrsi_pivot_atr_bracket import (
    EmaStochrsiPivotAtrBracket,
    EmaStochrsiPivotAtrBracketConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = EmaStochrsiPivotAtrBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
        )
        EmaStochrsiPivotAtrBracket(config)

    def test_advance_path(self):
        strategy = EmaStochrsiPivotAtrBracket(
            EmaStochrsiPivotAtrBracketConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
                ema_fast=5,
                ema_slow=10,
                rsi_length=3,
                stochastic_length=3,
                smooth_k=2,
                smooth_d=2,
                atr_length=3,
            )
        )
        bar_type = strategy.config.bar_type
        for i in range(40):
            close = 100.0 + (i % 7) - 3.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.5:.2f}"),
                high=Price.from_str(f"{close + 1.5:.2f}"),
                low=Price.from_str(f"{close - 1.5:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("100"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            state = strategy._advance(bar, trade=True)
            if state is not None:
                self.assertGreater(state.k, -1.0)


# --- V3 header -----------------------------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from strategies.ema_stochrsi_pivot_atr_bracket import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
Strategy = strategy_module.EmaStochrsiPivotAtrBracket
CONFIG_CLS = strategy_module.EmaStochrsiPivotAtrBracketConfig
SIZE_METHOD = "_qty"
SLUG = "ema-stochrsi-pivot-atr-bracket"
LEGACY_NOTIONAL = 0.3
STOP_PARAM = "atr_multiplier"
INVALID = [{'order_fraction': 0.5}, {'atr_multiplier': 0.005}, {'reward_risk_ratio': 0.005},
           {'max_total_exposure_fraction': 1.5}]


# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAM (stop parameter name).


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
    assert definitions[STOP_PARAM]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds



BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")
STATE = SimpleNamespace(close=100.0, atr_down=97.0, atr_up=103.0)


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, entry=(False, False), bracket=None):
    calls = []
    state = {"positions": [SimpleNamespace(avg_px_open=100.0)] if (long or short) else []}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, reward_risk_ratio=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _long_sl=0.0, _long_tp=0.0, _short_sl=0.0, _short_tp=0.0,
        _advance=lambda bar, trade: STATE,
        _update_arms=lambda st, flat: calls.append(("arms", flat)),
        _long_entry=lambda st: entry[0], _short_entry=lambda st: entry[1],
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    if bracket:
        for key, value in bracket.items():
            setattr(stub, key, value)
    for name in ("_bracket_hit", "_latch_exit", "_is_flat", "_open", "_clear_brackets"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


LONG_BRACKET = {"_long_sl": 97.0, "_long_tp": 106.0}
SHORT_BRACKET = {"_short_sl": 103.0, "_short_tp": 94.0}


def test_entry_records_bracket_from_signal_bar():
    stub, calls, _ = _bar_stub(entry=(True, False))
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)
    assert (stub._long_sl, stub._long_tp) == (97.0, 106.0)


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, entry=(True, False), bracket=SHORT_BRACKET)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls[-1] == ("close", INSTRUMENT, True)
    assert not [c for c in calls if c[0] == "enter"]
    state["positions"] = []
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)
    assert (stub._long_sl, stub._long_tp) == (97.0, 106.0) and stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, entry=(True, False), bracket=SHORT_BRACKET)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, entry=(True, False), bracket=SHORT_BRACKET)
    Strategy.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


@pytest.mark.parametrize("side,bar", [("long", (101.0, 97.0, 98.0)), ("long", (106.0, 99.0, 105.0)),
                                      ("short", (103.0, 99.0, 102.0)), ("short", (101.0, 94.0, 95.0))])
def test_bracket_touch_cancels_and_closes_reduce_only_without_entry(side, bar):
    bracket = LONG_BRACKET if side == "long" else SHORT_BRACKET
    stub, calls, _ = _bar_stub(long=side == "long", short=side == "short",
                               entry=(False, True) if side == "long" else (True, False), bracket=bracket)
    Strategy.on_bar(stub, _market_bar(*bar))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True), ("arms", True)]
    assert stub._exit_pending is True


def test_bracket_not_touched_holds():
    stub, calls, _ = _bar_stub(long=True, bracket=LONG_BRACKET)
    Strategy.on_bar(stub, _market_bar(105.9, 97.01, 100.0))
    assert calls == [("arms", False)]


@pytest.mark.parametrize("side", ["long", "short"])
def test_restart_position_without_bracket_state_is_closed(side):
    stub, calls, _ = _bar_stub(long=side == "long", short=side == "short")
    Strategy.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert ("cancel", INSTRUMENT) in calls and ("close", INSTRUMENT, True) in calls
    assert stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, entry=(True, False))
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, entry=(True, False), bracket=LONG_BRACKET)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert not [c for c in calls if c[0] in ("enter", "close")]
