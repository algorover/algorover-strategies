import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.reversal_volume_atr_bracket_flip import (
    ReversalVolumeAtrBracketFlip,
    ReversalVolumeAtrBracketFlipConfig,
)


def _bar(
    bar_type: BarType,
    open_: float,
    high: float,
    low: float,
    close: float,
    volume: float,
    ts: int,
) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.4f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = ReversalVolumeAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            lookback_period=8,
            volume_ma_length=5,
            atr_length=5,
        )
        self.strategy = ReversalVolumeAtrBracketFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.risk_reward_ratio, 2.0)

    def test_advance_numeric_path(self) -> None:
        close = 60000.0
        last = None
        for index in range(60):
            close += 250.0 if index % 2 else -180.0
            bar = _bar(
                self.bar_type,
                open_=close - 100.0,
                high=close + 400.0,
                low=close - 400.0,
                close=close,
                volume=500.0 + index * 10.0,
                ts=index,
            )
            last = self.strategy._advance(bar, trade=False)
        self.assertIsNotNone(last)


import json  # noqa: E402,F811
from pathlib import Path  # noqa: E402,F811

from nautilus_trader.model.data import BarType  # noqa: E402,F811
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402,F811

from strategies.reversal_volume_atr_bracket_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.ReversalVolumeAtrBracketFlip
CONFIG_CLS = strategy_module.ReversalVolumeAtrBracketFlipConfig
SIZE_METHOD = "_qty"
SLUG = "reversal-volume-atr-bracket-flip"
LEGACY_NOTIONAL = 0.3
INVALID = [{"order_fraction": 0.5}, {"stop_loss_atr_mult": 0.05}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_atr_mult"]


# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402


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


# --- Bracket / latch / flip behaviour (stubbed engine) ------------------------------

STUB_INSTRUMENT = "TEST-PERP.BINANCE"
BOUND = ["_latch_exit", "_is_flat", "_stage", "_open", "on_position_closed", "_restore_brackets",
         "_set_brackets", "_bracket_hit", "_clear_brackets"]


def _px(value):
    return SimpleNamespace(as_double=lambda: value)


def _flip_stub(*, long=False, short=False, pending=False, signals=None, avg_px_open=100.0,
               atr=2.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type="BAR", instrument=object(),
        config=SimpleNamespace(instrument_id=STUB_INSTRUMENT, stop_loss_atr_mult=1.5,
                               risk_reward_ratio=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _atr=SimpleNamespace(value=atr),
        _stop_price=0.0, _take_profit_price=0.0, _brackets_active=False,
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _stub_bar(high, low, close):
    return SimpleNamespace(bar_type="BAR", high=_px(high), low=_px(low), close=_px(close))


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_entry_sets_atr_bracket_and_stop_latches_without_same_bar_entry():
    stub, calls, state = _flip_stub(signals=(True, False))
    Strategy.on_bar(stub, _stub_bar(100.0, 100.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    assert (stub._stop_price, stub._take_profit_price) == (97.0, 106.0)
    state["long"], state["positions"] = True, [SimpleNamespace(avg_px_open=100.0)]
    stub._advance = lambda bar, trade: (False, True)
    Strategy.on_bar(stub, _stub_bar(100.0, 97.01, 99.0))
    assert calls[-1] == ("close", STUB_INSTRUMENT, True) and not stub._exit_pending
    calls.clear()
    stub._deferred_entry = None
    stub._brackets_active, stub._stop_price, stub._take_profit_price = True, 97.0, 106.0
    Strategy.on_bar(stub, _stub_bar(100.0, 97.0, 99.0))
    assert calls == [("cancel", STUB_INSTRUMENT), ("close", STUB_INSTRUMENT, True)]
    assert stub._exit_pending is True and not _entries(calls)


def test_short_take_profit_latches():
    stub, calls, _ = _flip_stub(short=True)
    stub._set_brackets(entry=100.0, long=False)
    assert (stub._stop_price, stub._take_profit_price) == (103.0, 94.0)
    Strategy.on_bar(stub, _stub_bar(100.0, 94.0, 95.0))
    assert calls == [("cancel", STUB_INSTRUMENT), ("close", STUB_INSTRUMENT, True)]


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _flip_stub(short=True, signals=(True, False))
    stub._set_brackets(entry=100.0, long=False)
    Strategy.on_bar(stub, _stub_bar(101.0, 99.0, 100.0))
    assert calls == [("close", STUB_INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0) and not stub._brackets_active
    state["positions"], state["short"] = [], False
    stub.on_position_closed(SimpleNamespace(instrument_id=STUB_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)
    assert (stub._stop_price, stub._take_profit_price) == (97.0, 106.0)


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, state = _flip_stub(short=True, signals=(True, False))
    stub._set_brackets(entry=100.0, long=False)
    Strategy.on_bar(stub, _stub_bar(101.0, 99.0, 100.0))
    stub.on_position_closed(SimpleNamespace(instrument_id=STUB_INSTRUMENT))
    assert not _entries(calls)
    stub, calls, state = _flip_stub(short=True, signals=(True, False))
    stub._set_brackets(entry=100.0, long=False)
    Strategy.on_bar(stub, _stub_bar(101.0, 99.0, 100.0))
    state["positions"], state["short"], state["pending"] = [], False, True
    stub.on_position_closed(SimpleNamespace(instrument_id=STUB_INSTRUMENT))
    assert not _entries(calls)


def test_restart_rebuilds_bracket_from_average_entry():
    stub, calls, _ = _flip_stub(long=True, avg_px_open=200.0)
    Strategy.on_bar(stub, _stub_bar(200.0, 197.5, 199.0))
    assert calls == [] and (stub._stop_price, stub._take_profit_price) == (197.0, 206.0)
    Strategy.on_bar(stub, _stub_bar(200.0, 197.0, 199.0))
    assert calls == [("cancel", STUB_INSTRUMENT), ("close", STUB_INSTRUMENT, True)]


def test_restart_without_record_or_atr_is_closed_via_latch():
    stub, calls, _ = _flip_stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _stub_bar(100.0, 100.0, 100.0))
    assert ("close", STUB_INSTRUMENT, True) in calls and stub._exit_pending is True
    stub, calls, _ = _flip_stub(short=True, atr=None)
    Strategy.on_bar(stub, _stub_bar(100.0, 100.0, 100.0))
    assert ("close", STUB_INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _flip_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    Strategy.on_bar(stub, _stub_bar(100.0, 100.0, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    state["pending"] = False
    stub._advance = lambda bar, trade: None
    Strategy.on_bar(stub, _stub_bar(100.0, 100.0, 100.0))
    assert stub._exit_pending is False


if __name__ == "__main__":
    unittest.main()
