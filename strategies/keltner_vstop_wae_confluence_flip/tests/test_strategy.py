import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.keltner_vstop_wae_confluence_flip import (
    KeltnerVstopWaeConfluenceFlip,
    KeltnerVstopWaeConfluenceFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = KeltnerVstopWaeConfluenceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = KeltnerVstopWaeConfluenceFlip(config)
        self.assertEqual(strategy.config.keltner_period, 200)

    def test_advance_numeric_path(self) -> None:
        config = KeltnerVstopWaeConfluenceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            keltner_period=20,
            keltner_mult=3,
            vstop_length=3,
            wae_channel_length=5,
            warmup_days=5,
        )
        strategy = KeltnerVstopWaeConfluenceFlip(config)
        bar_type = config.bar_type
        close = 50000.0
        for index in range(130):
            close += 50.0 if index % 3 else -20.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 10:.2f}"),
                high=Price.from_str(f"{close + 100:.2f}"),
                low=Price.from_str(f"{close - 100:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("10"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            result = strategy._advance(bar, trade=False)
            if index >= 120:
                self.assertIsNotNone(result)


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.keltner_vstop_wae_confluence_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.KeltnerVstopWaeConfluenceFlip
CONFIG_CLS = strategy_module.KeltnerVstopWaeConfluenceFlipConfig
SIZE_METHOD = "_qty"
SLUG = "keltner-vstop-wae-confluence-flip"
LEGACY_NOTIONAL = 0.3
INVALID = [{"order_fraction": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_pct"]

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


# --- Stop / reversal behaviour (stubbed engine) --------------------------------------
INSTRUMENT = "TEST-PERP.BINANCE"
BOUND = ["_stop_hit", "_latch_exit", "_is_flat", "_stage"]
NONE = dict(long_entry=False, short_entry=False, exit_long=False, exit_short=False)


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _trade(stub, high=100.0, low=100.0, close=100.0, **signals):
    Strategy._trade(stub, high, low, close, **{**NONE, **signals})


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_flat_entry_enters_directly():
    stub, calls, _ = _stub()
    _trade(stub, short_entry=True)
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(short=True)
    _trade(stub, long_entry=True)
    assert calls == [("close", INSTRUMENT, True)]
    state["positions"], state["short"] = [], False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_signal_exit_then_opposite_entry_is_deferred_until_flat():
    stub, calls, state = _stub(long=True)
    _trade(stub, exit_long=True, short_entry=True)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.0)
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls)
    stub2, calls2, state2 = _stub(long=True)
    _trade(stub2, exit_long=True, short_entry=True)
    state2["positions"], state2["long"], state2["pending"] = [], False, True
    Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls2)
    state2["pending"] = False
    stub2._deferred_entry = (OrderSide.SELL, 100.0)
    Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls2[-1] == ("enter", OrderSide.SELL, 100.0)


def test_long_stop_from_actual_average_entry_latches_without_entry():
    stub, calls, _ = _stub(long=True)
    _trade(stub, low=95.0000001, short_entry=True)
    assert not [c for c in calls if c[0] == "cancel"]
    stub, calls, _ = _stub(long=True)
    _trade(stub, low=95.0, short_entry=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_stop_from_actual_average_entry():
    stub, calls, _ = _stub(short=True)
    _trade(stub, high=104.9999999)
    assert not calls
    _trade(stub, high=105.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _stub(long=True, open_positions=[])
    _trade(stub)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub, calls, _ = _stub(short=True, avg_px_open=0.0)
    _trade(stub)
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True)
    stub._exit_pending = True
    _trade(stub, long_entry=True)
    assert stub._exit_pending is True and not _entries(calls)
    state["pending"] = False
    _trade(stub)
    assert stub._exit_pending is False


def test_same_side_entry_does_not_add_exposure():
    stub, calls, _ = _stub(long=True)
    _trade(stub, long_entry=True)
    assert not calls


if __name__ == "__main__":
    unittest.main()
