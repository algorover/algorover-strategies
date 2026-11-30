import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_cross_rsi_adx_atr_trail_flip import (
    EmaCrossRsiAdxAtrTrailFlip,
    EmaCrossRsiAdxAtrTrailFlipConfig,
)


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = EmaCrossRsiAdxAtrTrailFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_length=10,
            rsi_length=5,
            adx_length=5,
            atr_length=5,
        )
        self.strategy = EmaCrossRsiAdxAtrTrailFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.adx_threshold, 20.0)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(50):
            close += 80.0 if index % 2 else -40.0
            bar = _bar(self.bar_type, close + 100.0, close - 100.0, close, index)
            self.strategy._advance(bar, trade=False)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.ema_cross_rsi_adx_atr_trail_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
CLS = EmaCrossRsiAdxAtrTrailFlip
CFG = EmaCrossRsiAdxAtrTrailFlipConfig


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
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / 200.0
    assert one == pytest.approx(expected, abs=0.01)
    assert two == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, open=_price(close), high=_price(high),
                           low=_price(low), close=_price(close))


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              positions=None, atr=2.0):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": positions if positions is not None else
             ([SimpleNamespace(avg_px_open=100.0)] if (long or short) else [])}
    real = CLS(CFG(instrument_id=InstrumentId.from_str(INSTRUMENT), bar_type=BAR))
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(), config=real.config,
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _atr=SimpleNamespace(value=atr, initialized=atr is not None),
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: state["pending"],
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel", str(i))),
        close_all_positions=lambda i, reduce_only: calls.append(("close", str(i), reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in dir(CLS):
        if (name.startswith("_") and not name.startswith("__") and name not in vars(stub)
                and callable(getattr(CLS, name)) and name != "_qty"):
            setattr(stub, name, MethodType(getattr(CLS, name), stub))
    stub._stop_price = stub._take_profit_price = 0.0
    stub._trail_distance = stub._trail_anchor = 0.0
    return stub, calls, state


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=(True, False))
    stub._stop_price, stub._take_profit_price = 200.0, 50.0
    CLS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=InstrumentId.from_str(INSTRUMENT)))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed: no opening
    state["positions"] = []
    stub._deferred_entry = (OrderSide.BUY, 101.0)
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=InstrumentId.from_str(INSTRUMENT)))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._stop_price < 101.0 < stub._take_profit_price


def test_deferred_flip_not_opened_with_pending_orders():
    stub, calls, state = _bar_stub(short=True, signals=(True, False))
    stub._stop_price, stub._take_profit_price = 200.0, 50.0
    CLS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    state["positions"], state["pending"] = [], True
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=InstrumentId.from_str(INSTRUMENT)))
    assert not [c for c in calls if c[0] == "enter"]


def test_stop_hit_cancels_and_closes_reduce_only_without_flip():
    stub, calls, state = _bar_stub(long=True, signals=(False, True))
    stub._stop_price, stub._take_profit_price = 95.0, 110.0
    CLS.on_bar(stub, _market_bar(100.0, 94.9, 95.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    state["long"], state["positions"], state["pending"] = False, [], True
    CLS.on_bar(stub, _market_bar(100.0, 94.9, 95.5))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    CLS.on_bar(stub, _market_bar(100.0, 94.9, 95.5))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.SELL, 95.5)


def test_short_stop_uses_armed_level():
    stub, calls, _ = _bar_stub(short=True)
    stub._stop_price, stub._take_profit_price = 105.0, 90.0
    CLS.on_bar(stub, _market_bar(104.9, 99.0, 100.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(105.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_take_profit_closes_without_latch():
    stub, calls, _ = _bar_stub(long=True)
    stub._stop_price, stub._take_profit_price = 90.0, 105.0
    CLS.on_bar(stub, _market_bar(105.0, 99.0, 104.0))
    assert calls == [("close", INSTRUMENT, True)] and stub._exit_pending is False


def test_restart_rebuilds_brackets_from_average_entry():
    stub, calls, _ = _bar_stub(long=True, atr=2.0)
    CLS.on_bar(stub, _market_bar(100.0, 99.5, 100.0))
    assert calls == []
    assert stub._stop_price == pytest.approx(100.0 - 2.5 * 2.0)
    assert stub._take_profit_price == pytest.approx(100.0 + 1.5 * 2.0)


def test_restart_rebuilt_stop_is_enforced():
    stub, calls, _ = _bar_stub(short=True, atr=2.0)
    CLS.on_bar(stub, _market_bar(100.0 + 2.5 * 2.0, 99.5, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


@pytest.mark.parametrize("kwargs", [{"positions": []}, {"atr": None}])
def test_restart_without_derivable_stop_closes_through_latch(kwargs):
    stub, calls, _ = _bar_stub(long=True, signals=(True, False), **kwargs)
    CLS.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_same_side_signal_or_pending_does_not_trade():
    stub, calls, _ = _bar_stub(long=True, signals=(True, False))
    stub._stop_price, stub._take_profit_price = 90.0, 110.0
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _bar_stub(pending=True, signals=(True, False))
    CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls == [] and calls2 == []


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CFG(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 1.2},
    {"atr_stop_mult": 0.05},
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
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    assert profile["shorting_required"] is True
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False


if __name__ == "__main__":
    unittest.main()
