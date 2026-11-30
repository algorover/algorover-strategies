import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ichimoku_tk_cloud_rsi_ma_flip import IchimokuTkCloudRsiMaFlip, IchimokuTkCloudRsiMaFlipConfig
from strategies.ichimoku_tk_cloud_rsi_ma_flip import strategy as strategy_module

STRATEGY_CLASS = IchimokuTkCloudRsiMaFlip
CONFIG_CLASS = IchimokuTkCloudRsiMaFlipConfig
LEGACY_NOTIONAL_FRACTION = 0.3


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = IchimokuTkCloudRsiMaFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            use_rsi_filter=False,
        )
        strategy = IchimokuTkCloudRsiMaFlip(config)
        self.assertEqual(strategy.config.tenkan_period, 9)

    def test_advance_synthetic_bars(self):
        config = IchimokuTkCloudRsiMaFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            use_rsi_filter=False,
        )
        strategy = IchimokuTkCloudRsiMaFlip(config)
        for i in range(260):
            strategy._advance(_bar(50000.0 + i * 10.0, i + 1), trade=False)



# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = STRATEGY_CLASS._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"] == strategy_module.STRATEGY_SLUG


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
    return CONFIG_CLASS.parse(json.dumps(cfg))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY_CLASS(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL_FRACTION)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


INSTRUMENT = "BTCUSDT-PERP.BINANCE"
DAILY = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
WEEKLY = BarType.from_str("BTCUSDT-PERP.BINANCE-1-WEEK-LAST-EXTERNAL")


def _state(long=False, short=False, exit_long=False, exit_short=False):
    return {"long_signal": long, "short_signal": short, "exit_long": exit_long,
            "exit_short": exit_short, "cloud_min": 90.0, "cloud_max": 110.0}


def _bar_stub(*, long=False, short=False, pending=False, state=None, stop=95.0):
    calls = []
    positions = {"open": [object()] if (long or short) else []}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=DAILY, weekly_bar_type=WEEKLY, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, use_rsi_filter=True,
                               allow_long=True, allow_short=True),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: positions["open"]),
        _exit_pending=False, _deferred_entry=None, _trailing_stop_price=stop,
        _advance=lambda bar, trade: state,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price, stop: calls.append(("enter", side, price, stop)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_close_position"):
        setattr(stub, name, MethodType(getattr(IchimokuTkCloudRsiMaFlip, name), stub))
    return stub, calls, positions


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=DAILY, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, positions = _bar_stub(short=True, state=_state(long=True), stop=120.0)
    IchimokuTkCloudRsiMaFlip.on_bar(stub, _market_bar(105.0, 99.0, 104.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 104.0, 90.0)
    positions["open"] = []
    IchimokuTkCloudRsiMaFlip.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 104.0, 90.0)
    assert stub._deferred_entry is None


def test_signal_exit_defers_opposite_entry_until_flat_without_pending():
    stub, calls, positions = _bar_stub(long=True, state=_state(short=True, exit_long=True), stop=80.0)
    IchimokuTkCloudRsiMaFlip.on_bar(stub, _market_bar(105.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    IchimokuTkCloudRsiMaFlip.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub2, calls2, positions2 = _bar_stub(long=True, state=_state(short=True, exit_long=True), stop=80.0)
    IchimokuTkCloudRsiMaFlip.on_bar(stub2, _market_bar(105.0, 99.0, 100.0))
    positions2["open"] = []
    stub2._has_pending = lambda: True
    IchimokuTkCloudRsiMaFlip.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_cloud_stop_cancels_and_latches_reduce_only_close():
    stub, calls, _ = _bar_stub(long=True, state=_state(short=True), stop=95.0)
    IchimokuTkCloudRsiMaFlip.on_bar(stub, _market_bar(101.0, 94.9, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_cloud_stop_uses_recorded_level():
    stub, calls, _ = _bar_stub(short=True, state=_state(), stop=110.0)
    IchimokuTkCloudRsiMaFlip.on_bar(stub, _market_bar(109.9, 99.0, 105.0))
    assert calls == []
    IchimokuTkCloudRsiMaFlip.on_bar(stub, _market_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_recorded_stop_is_closed_by_latch():
    stub, calls, _ = _bar_stub(long=True, state=None, stop=0.0)
    IchimokuTkCloudRsiMaFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, state=_state(long=True))
    stub._exit_pending = True
    IchimokuTkCloudRsiMaFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    IchimokuTkCloudRsiMaFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0, 90.0)


def test_flat_entry_records_cloud_stop_only_after_submission():
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT), _trailing_stop_price=0.0,
        _qty=lambda price: None, submitted=[],
    )
    stub.submit_order = lambda order: stub.submitted.append(order)
    IchimokuTkCloudRsiMaFlip._enter(stub, OrderSide.BUY, 100.0, 90.0)
    assert stub.submitted == [] and stub._trailing_stop_price == 0.0


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.3},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        IchimokuTkCloudRsiMaFlip(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
