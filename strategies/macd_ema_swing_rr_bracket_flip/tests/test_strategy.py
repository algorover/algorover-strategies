import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.macd_ema_swing_rr_bracket_flip import MacdEmaSwingRrBracketFlip, MacdEmaSwingRrBracketFlipConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int, spread: float = 1.0) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=px,
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=px,
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MacdEmaSwingRrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = MacdEmaSwingRrBracketFlip(config)
        self.assertEqual(strategy.config.order_fraction, 0.30)

    def test_advance_warmup_path(self):
        config = MacdEmaSwingRrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = MacdEmaSwingRrBracketFlip(config)
        for index in range(1, 250):
            strategy._advance(_make_bar(100.0 + index * 0.05, index=index), trade=False)
        result = strategy._advance(_make_bar(110.0, index=9999), trade=True)
        self.assertIsNotNone(result)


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

from strategies.macd_ema_swing_rr_bracket_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = strategy_module.MacdEmaSwingRrBracketFlip
SLUG = "macd-ema-swing-rr-bracket-flip"
V3_INSTRUMENT = "BTCUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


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
    return strategy_module.MacdEmaSwingRrBracketFlipConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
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
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}




def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False), entry_side=None,
              stop=0.0, target=0.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=100.0)] if (long or short) else []
    box = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short,
                                  is_flat=lambda i: not (long or short)),
        cache=SimpleNamespace(positions_open=lambda **kw: box["positions"]),
        _exit_pending=False, _entry_side=entry_side, _stop_price=stop, _take_profit=target,
        _advance=lambda bar, trade: signals if trade else None,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_latch_exit", "_clear_bracket"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls


def _market_bar(high, low, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=V3_BAR, high=value(high), low=value(low), close=value(close),
                           volume=value(1.0), ts_event=0)


LATCHED = [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_flat_signal_enters_through_sizing_path():
    stub, calls = _bar_stub(signals=(True, False))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    stub2, calls2 = _bar_stub(signals=(False, True))
    CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls2 == [("enter", OrderSide.SELL, 100.0)]


def test_long_stop_hit_latches_reduce_only_close():
    stub, calls = _bar_stub(long=True, entry_side=OrderSide.BUY, stop=95.0, target=110.0,
                            signals=(False, True))
    CLS.on_bar(stub, _market_bar(101.0, 95.01, 100.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(101.0, 95.0, 100.0))
    assert calls == LATCHED
    assert stub._exit_pending is True and stub._entry_side is None and stub._stop_price == 0.0


def test_short_stop_and_target_hit_close():
    stub, calls = _bar_stub(short=True, entry_side=OrderSide.SELL, stop=105.0, target=90.0)
    CLS.on_bar(stub, _market_bar(105.0, 99.0, 100.0))
    assert calls == LATCHED
    stub2, calls2 = _bar_stub(short=True, entry_side=OrderSide.SELL, stop=105.0, target=90.0)
    CLS.on_bar(stub2, _market_bar(101.0, 90.0, 95.0))
    assert calls2 == LATCHED


def test_opposite_signal_while_in_position_does_not_reverse():
    stub, calls = _bar_stub(long=True, entry_side=OrderSide.BUY, stop=95.0, target=110.0,
                            signals=(False, True))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_restart_position_without_entry_state_is_closed():
    stub, calls = _bar_stub(long=True, entry_side=None, stop=100.0, target=100.0)
    CLS.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert calls == LATCHED and stub._exit_pending is True


def test_restart_net_position_without_strategy_record_is_closed():
    stub, calls = _bar_stub(short=True, entry_side=OrderSide.SELL, stop=105.0, target=90.0,
                            open_positions=[])
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == LATCHED


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_bracket_rebuilds_from_float_avg_px_open():
    strategy = CLS(_config())
    strategy._risk_long = 0.05
    fake_portfolio = SimpleNamespace(is_net_long=lambda i: True, is_net_short=lambda i: False,
                                     is_flat=lambda i: False)
    fake_cache = SimpleNamespace(positions_open=lambda **kw: [SimpleNamespace(avg_px_open=200.0)])
    stub = SimpleNamespace(config=strategy.config, portfolio=fake_portfolio, cache=fake_cache, id="S-1",
                           _ema=SimpleNamespace(update_raw=lambda v: None, initialized=True, value=150.0),
                           _macd=SimpleNamespace(update_raw=lambda v: None, initialized=True, line=1.0,
                                                 signal=SimpleNamespace(value=0.5)),
                           _highs=__import__("collections").deque([210.0] * 7, maxlen=7),
                           _lows=__import__("collections").deque([190.0] * 7, maxlen=7),
                           _prev_macd=0.0, _prev_signal=0.0, _risk_long=0.05, _risk_short=0.0,
                           _stop_price=0.0, _take_profit=0.0)
    CLS._advance(stub, _market_bar(205.0, 195.0, 200.0), trade=False)
    assert stub._stop_price == pytest.approx(190.0)
    assert stub._take_profit == pytest.approx(200.0 * (1 + 2.0 * 0.05))


if __name__ == "__main__":
    unittest.main()
