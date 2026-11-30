import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.keltner_dmi_breakout_long import KeltnerDmiBreakoutLong, KeltnerDmiBreakoutLongConfig


def _bar(bar_type: BarType, close: float, index: int, *, open_px: float | None = None) -> Bar:
    ts = index * 86_400_000_000_000
    op = open_px if open_px is not None else close - 100.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{op:.2f}"),
        high=Price.from_str(f"{close + 500:.2f}"),
        low=Price.from_str(f"{close - 500:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = KeltnerDmiBreakoutLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = KeltnerDmiBreakoutLong(config)
        self.assertEqual(strategy.config.keltner_length, 81)

    def test_advance_synthetic_bars(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        config = KeltnerDmiBreakoutLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
            ribbon_period=10,
            keltner_length=10,
            di_length=5,
        )
        strategy = KeltnerDmiBreakoutLong(config)
        price = 50000.0
        for index in range(40):
            price += 200.0
            strategy._advance(_bar(bar_type, price, index), trade=False)



import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402

from strategies.keltner_dmi_breakout_long import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.KeltnerDmiBreakoutLong
CONFIG_CLS = strategy_module.KeltnerDmiBreakoutLongConfig
SIZE_METHOD = "_qty"
SLUG = "keltner-dmi-breakout-long"
LEGACY_NOTIONAL = 0.3
INVALID = [{"order_fraction": 0.5}, {"stop_loss_pct": 0.001}, {"stop_loss_pct": 100.0},
           {"take_profit_1_fraction": 1.5}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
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







# --- Exit / latch behaviour (stubbed engine) -----------------------------------------

INSTRUMENT = "TEST-PERP.BINANCE"
BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = ["_exit_levels", "_latch_exit"]
STATE_NONE = {"lower": 50.0, "upper": 150.0, "entry_long": False}
STATE_LONG = {"lower": 50.0, "upper": 150.0, "entry_long": True}


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, pending=False, state=None, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    book = {"positions": positions if open_positions is None else open_positions, "long": long}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=4.0, take_profit_1_pct=4.5,
                               take_profit_1_fraction=0.15, take_profit_2_pct=20.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: book["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: book["positions"]),
        _exit_pending=False, _tp1_done=False,
        _advance=lambda *a, **k: STATE_NONE if state is None else state,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _partial_close=lambda fraction: calls.append(("partial", fraction)),
        _enter=lambda price: calls.append(("enter", price)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, book


def test_stop_from_actual_average_entry_latches_without_entry():
    level = 100.0 * (1.0 - 0.04)
    stub, calls, _ = _bar_stub(long=True, state=STATE_LONG)
    Strategy.on_bar(stub, _market_bar(100.0, level * 1.0000001, 100.0))
    assert not calls
    Strategy.on_bar(stub, _market_bar(100.0, level, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_close_below_lower_band_exits_through_latch():
    stub, calls, _ = _bar_stub(long=True)
    Strategy.on_bar(stub, _market_bar(100.0, 49.0, 49.5))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_partial_target_then_full_target():
    stub, calls, _ = _bar_stub(long=True)
    Strategy.on_bar(stub, _market_bar(104.5, 100.0, 104.0))
    assert calls == [("partial", 0.15)] and stub._tp1_done is True
    Strategy.on_bar(stub, _market_bar(110.0, 100.0, 104.0))
    assert calls == [("partial", 0.15)]
    Strategy.on_bar(stub, _market_bar(120.0, 100.0, 104.0))
    assert calls[-2:] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_partial_close_uses_actual_position_reduce_only():
    submitted = []
    instrument = SimpleNamespace(make_qty=lambda raw, round_down: SimpleNamespace(
        as_double=lambda: int(raw * 100) / 100, value=int(raw * 100) / 100))
    factory = SimpleNamespace(market=lambda **kw: kw)
    stub = SimpleNamespace(
        id="S-1", instrument=instrument, order_factory=factory,
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        cache=SimpleNamespace(positions_open=lambda **kw: [SimpleNamespace(quantity=2.0)]),
        submit_order=submitted.append,
    )
    Strategy._partial_close(stub, 0.15)
    assert submitted[0]["reduce_only"] is True
    assert submitted[0]["quantity"].as_double() == pytest.approx(0.3)


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, open_positions=[], state=STATE_LONG)
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub, calls, _ = _bar_stub(long=True, avg_px_open=0.0)
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_restart_rebuilds_stop_from_average_entry():
    # No in-memory bracket state: the stop comes from the cached avg_px_open.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    Strategy.on_bar(stub, _market_bar(200.0, 192.0, 195.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, book = _bar_stub(pending=True, state=STATE_LONG)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(200.0, 100.0, 200.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(200.0, 100.0, 200.0))
    assert stub._exit_pending is False


def test_long_signal_does_not_add_to_open_position():
    stub, calls, _ = _bar_stub(long=True, state=STATE_LONG)
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    assert not calls


def test_flat_signal_enters_and_pending_blocks_entry():
    stub, calls, _ = _bar_stub(state=STATE_LONG)
    Strategy.on_bar(stub, _market_bar(160.0, 150.0, 155.0))
    assert calls == [("enter", 155.0)]
    stub, calls, _ = _bar_stub(state=STATE_LONG, pending=True)
    Strategy.on_bar(stub, _market_bar(160.0, 150.0, 155.0))
    assert not calls


if __name__ == "__main__":
    unittest.main()
