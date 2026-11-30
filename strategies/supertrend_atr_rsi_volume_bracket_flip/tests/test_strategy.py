import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.supertrend_atr_rsi_volume_bracket_flip import (
    SupertrendAtrRsiVolumeBracketFlip,
    SupertrendAtrRsiVolumeBracketFlipConfig,
)


def _bar(bar_type: BarType, open_px: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_px:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1200.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = SupertrendAtrRsiVolumeBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            volume_ma_length=10,
        )
        self.strategy = SupertrendAtrRsiVolumeBracketFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.risk_reward_ratio, 2.0)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(60):
            close += 800.0 if index % 4 == 0 else -300.0
            bar = _bar(
                self.bar_type,
                open_px=close - 200.0,
                high=close + 500.0,
                low=close - 500.0,
                close=close,
                ts=index,
            )
            result = self.strategy._advance(bar, trade=False)
            if index >= 45:
                self.assertIsNotNone(result)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.supertrend_atr_rsi_volume_bracket_flip import strategy as strategy_module
from strategies.supertrend_atr_rsi_volume_bracket_flip.strategy import SupertrendAtrRsiVolumeBracketFlip as _Strategy
from strategies.supertrend_atr_rsi_volume_bracket_flip.strategy import SupertrendAtrRsiVolumeBracketFlipConfig as _Config

PACKAGE = _Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
BAR = _BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return _json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"] == "supertrend-atr-rsi-volume-bracket-flip"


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
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


@pytest.mark.parametrize("overrides", [{'order_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _Strategy(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in []:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds



def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              open_positions=None, stop=0.0, target=0.0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=100.0)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, risk_reward_ratio=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _stop_price=stop, _take_profit_price=target,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_latch_exit", "_is_flat", "_bracket_hit", "_clear_brackets"):
        setattr(stub, name, MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_recorded_stop_latches_reduce_only_close_without_reentry():
    stub, calls, _ = _bar_stub(long=True, stop=95.0, target=110.0, signals=(False, True))
    _Strategy.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._stop_price == 0.0


def test_short_bracket_uses_recorded_levels():
    stub, calls, _ = _bar_stub(short=True, stop=105.0, target=90.0)
    _Strategy.on_bar(stub, _market_bar(104.99, 90.01, 100.0))
    assert calls == []
    _Strategy.on_bar(stub, _market_bar(105.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_recorded_brackets_is_closed():
    stub, calls, _ = _bar_stub(long=True)
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub2, calls2, _ = _bar_stub(long=True, stop=95.0, target=110.0, open_positions=[])
    _Strategy.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls2 == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, stop=110.0, target=80.0, signals=(True, False))
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    state["positions"] = []
    _Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, stop=110.0, target=80.0, signals=(True, False))
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    _Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, stop=110.0, target=80.0, signals=(True, False))
    _Strategy.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    _Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_signal_does_not_add_exposure():
    stub, calls, _ = _bar_stub(long=True, stop=90.0, target=120.0, signals=(True, False))
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_rejected_sizing_clears_brackets():
    stub = SimpleNamespace(
        _atr=SimpleNamespace(value=5.0), _stop_price=0.0, _take_profit_price=0.0,
        config=SimpleNamespace(risk_reward_ratio=2.0), _qty=lambda price: None,
    )
    for name in ("_set_brackets", "_clear_brackets"):
        setattr(stub, name, MethodType(getattr(_Strategy, name), stub))
    _Strategy._enter(stub, OrderSide.BUY, 100.0)
    assert stub._stop_price == 0.0 and stub._take_profit_price == 0.0


if __name__ == "__main__":
    unittest.main()
