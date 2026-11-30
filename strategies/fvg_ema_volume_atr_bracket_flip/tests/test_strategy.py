import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.fvg_ema_volume_atr_bracket_flip import (
    FvgEmaVolumeAtrBracketFlip,
    FvgEmaVolumeAtrBracketFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(i: int, close: float, volume: float = 100.0) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 5:.2f}"),
        high=Price.from_str(f"{close + 10:.2f}"),
        low=Price.from_str(f"{close - 10:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.2f}"),
        ts_event=i,
        ts_init=i,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = FvgEmaVolumeAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(FvgEmaVolumeAtrBracketFlip(config).config.ema_fast_length, 50)

    def test_advance_smoke(self) -> None:
        config = FvgEmaVolumeAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = FvgEmaVolumeAtrBracketFlip(config)
        n_bars = min(3000, config.warmup_days * 1)
        price = 50000.0
        for i in range(n_bars):
            price += (i % 7 - 3) * 250.0
            long_sig, short_sig = strategy._advance(
                _bar(i, price, volume=500.0 if i % 5 == 0 else 50.0),
                trade=False,
            )
            self.assertIsInstance(long_sig, bool)
            self.assertIsInstance(short_sig, bool)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest
from nautilus_trader.model.enums import OrderSide as _Side

from strategies.fvg_ema_volume_atr_bracket_flip import strategy as strategy_module
from strategies.fvg_ema_volume_atr_bracket_flip import (
    FvgEmaVolumeAtrBracketFlip as _Strategy, FvgEmaVolumeAtrBracketFlipConfig as _Config,
)

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "fvg-ema-volume-atr-bracket-flip"
V3_INSTRUMENT = "V3TEST-PERP.BINANCE"
V3_BAR = BarType.from_str("V3TEST-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _Strategy(_config())
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= {
        c["kind"] for c in manifest["risk_controls"]}


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_config(**overrides))


def _market_bar(high, low, close):
    return _NS(bar_type=V3_BAR, high=_NS(as_double=lambda: high),
               low=_NS(as_double=lambda: low), close=_NS(as_double=lambda: close), ts_event=0)


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False), avg_px_open=100.0,
              open_positions=None, atr=10.0, bracket=None):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = _NS(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=_NS(instrument_id=V3_INSTRUMENT, stop_loss_atr_mult=1.2, take_profit_atr_mult=2.0),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _atr=_NS(value=atr, initialized=atr is not None),
        _exit_pending=False, _deferred_entry=None,
        _bracket_set=bracket is not None,
        _stop_price=bracket[0] if bracket else 0.0,
        _take_profit_price=bracket[1] if bracket else 0.0,
        _advance=lambda bar, trade=True: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda *entry: calls.append(("enter",) + entry),
    )
    for name in ("_exit_hit", "_bracket_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def test_long_stop_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, bracket=(88.0, 120.0))
    _Strategy.on_bar(stub, _market_bar(119.0, 88.01, 100.0))
    assert calls == []
    _Strategy.on_bar(stub, _market_bar(100.0, 88.0, 90.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_take_profit_and_stop():
    stub, calls, _ = _bar_stub(short=True, bracket=(112.0, 80.0))
    _Strategy.on_bar(stub, _market_bar(111.9, 80.1, 100.0))
    assert calls == []
    _Strategy.on_bar(stub, _market_bar(112.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_restart_rebuilds_bracket_from_average_entry_or_closes():
    # No recorded bracket after a restart: rebuilt from avg_px_open with the current ATR.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0, atr=10.0)
    _Strategy.on_bar(stub, _market_bar(201.0, 188.01, 200.0))
    assert calls == [] and stub._bracket_set is True
    assert stub._stop_price == pytest.approx(188.0) and stub._take_profit_price == pytest.approx(220.0)
    _Strategy.on_bar(stub, _market_bar(201.0, 188.0, 200.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    # ATR not ready: close via the latch rather than hold unprotected.
    stub2, calls2, _ = _bar_stub(short=True, atr=None)
    _Strategy.on_bar(stub2, _market_bar(100.1, 99.9, 100.0))
    assert ("close", V3_INSTRUMENT, True) in calls2 and stub2._exit_pending is True
    # Net position without a strategy position record: close.
    stub3, calls3, _ = _bar_stub(long=True, open_positions=[], bracket=(50.0, 500.0))
    _Strategy.on_bar(stub3, _market_bar(101.0, 99.9, 100.0))
    assert ("close", V3_INSTRUMENT, True) in calls3 and stub3._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert stub._exit_pending is False
    assert calls[-1] == ("enter", _Side.BUY, 100.0, 88.0, 120.0)


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=(True, False), bracket=(150.0, 50.0))
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (_Side.BUY, 100.0, 88.0, 120.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (_Side.BUY, 100.0, 88.0, 120.0)
    state["positions"] = []
    stub._has_pending = lambda: True
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (_Side.BUY, 100.0, 88.0, 120.0)
    stub._has_pending = lambda: False
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY, 100.0, 88.0, 120.0) and stub._deferred_entry is None


def test_flat_entry_same_side_hold_and_pending_guard():
    stub, calls, _ = _bar_stub(signals=(False, True))
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert calls == [("enter", _Side.SELL, 100.0, 112.0, 80.0)]
    stub2, calls2, _ = _bar_stub(long=True, signals=(True, False), bracket=(50.0, 500.0))
    _Strategy.on_bar(stub2, _market_bar(100.1, 99.9, 100.0))
    assert calls2 == []
    stub3, calls3, _ = _bar_stub(signals=(True, False), pending=True)
    _Strategy.on_bar(stub3, _market_bar(100.1, 99.9, 100.0))
    assert calls3 == []


def test_enter_records_bracket_only_after_approved_sizing():
    submitted = []
    stub = _NS(config=_NS(instrument_id=V3_INSTRUMENT), _stop_price=0.0, _take_profit_price=0.0,
               _bracket_set=False, _qty=lambda price: None,
               order_factory=_NS(market=lambda **kw: kw), submit_order=submitted.append)
    _Strategy._enter(stub, _Side.BUY, 100.0, 88.0, 120.0)
    assert submitted == [] and stub._bracket_set is False
    stub._qty = lambda price: 1.5
    _Strategy._enter(stub, _Side.BUY, 100.0, 88.0, 120.0)
    assert submitted[0]["quantity"] == 1.5 and submitted[0]["order_side"] == _Side.BUY
    assert (stub._stop_price, stub._take_profit_price, stub._bracket_set) == (88.0, 120.0, True)


if __name__ == "__main__":
    unittest.main()
