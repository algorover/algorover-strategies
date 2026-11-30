import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dual_momentum_stance_stop_flip import (
    DualMomentumStanceStopFlip,
    DualMomentumStanceStopFlipConfig,
)


def _day_bar(open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = DualMomentumStanceStopFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DualMomentumStanceStopFlip(config)
        self.assertEqual(strategy.config.momentum_length, 18)

    def test_advance_runs_without_exception(self) -> None:
        strategy = DualMomentumStanceStopFlip(
            DualMomentumStanceStopFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                momentum_length=3,
            )
        )
        price = 100.0
        for i in range(15):
            price += 1.0 if i % 2 == 0 else -0.5
            strategy._advance(
                _day_bar(price - 0.5, price + 1.0, price - 1.0, price, i * 86_400_000_000_000),
                trade=False,
            )

    def test_stop_uses_entry_price(self) -> None:
        strategy = DualMomentumStanceStopFlip(
            DualMomentumStanceStopFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                long_stop_loss_pct=8.0,
            )
        )
        strategy._set_long_stop(100.0)
        self.assertAlmostEqual(strategy._stop_price, 92.0)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_momentum_stance_stop_flip import strategy as strategy_module
from strategies.dual_momentum_stance_stop_flip.strategy import DualMomentumStanceStopFlip, DualMomentumStanceStopFlipConfig

PACKAGE = Path(__file__).resolve().parents[1]
CLS = DualMomentumStanceStopFlip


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
        result = CLS._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    stub = _sizing_stub(leverage=1.0, max_equivalent_leverage=20.0)
    cfg = stub.config
    one = _size(stub)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg.initial_capital * 1.0 * cfg.order_fraction / (100.0 * 2.0)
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
    return DualMomentumStanceStopFlipConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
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
    assert definitions["long_stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


from nautilus_trader.model.enums import OrderSide
from algorover_backtest_core.discovery import resolve_strategy

INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
SIGNAL_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar_stub(*, side=None, pending=False, state=None, avg_px_open=100.0, open_positions=None,
              stop=0.0, allow_long=True, allow_short=True):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if side else []
    holder = {"positions": positions if open_positions is None else open_positions,
              "side": side, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, long_stop_loss_pct=8.0,
                               short_stop_loss_pct=7.0, allow_long=allow_long,
                               allow_short=allow_short),
        portfolio=SimpleNamespace(is_net_long=lambda i: holder["side"] == "long",
                                  is_net_short=lambda i: holder["side"] == "short"),
        cache=SimpleNamespace(positions_open=lambda **kw: holder["positions"]),
        _exit_pending=False, _deferred_entry=None, _stop_price=stop,
        _advance=lambda bar, trade: state,
        _has_pending=lambda: holder["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda order_side, price: calls.append(("enter", order_side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_flip", "_open", "_is_flat", "_set_long_stop",
                 "_set_short_stop"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, holder


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_average_entry_stop_latches_reduce_only_close_until_flat():
    stub, calls, holder = _bar_stub(side="long", state=(True, False, False, False))
    CLS.on_bar(stub, _market_bar(101.0, 92.01, 95.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(101.0, 92.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    holder.update(side=None, positions=[], pending=True)
    CLS.on_bar(stub, _market_bar(101.0, 91.0, 95.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    holder["pending"] = False
    CLS.on_bar(stub, _market_bar(101.0, 91.0, 95.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 95.0)


def test_source_gated_stop_still_applies():
    stub, calls, _ = _bar_stub(side="short", state=(False, False, False, True), stop=104.0,
                               avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(104.0, 99.0, 103.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_short_average_entry_stop_boundary():
    stub, calls, _ = _bar_stub(side="short", state=(False, False, False, False))
    CLS.on_bar(stub, _market_bar(106.99, 99.0, 103.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(107.0, 99.0, 103.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_reversal_closes_first_and_does_not_open_while_opposite_side_open():
    stub, calls, holder = _bar_stub(side="short", state=(True, False, True, False))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0, True)
    event = SimpleNamespace(instrument_id=INSTRUMENT)
    holder["pending"] = True
    CLS.on_position_closed(stub, event)
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.BUY, 100.0, True)
    holder.update(side=None, positions=[], pending=False)
    CLS.on_position_closed(stub, event)
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)
    assert stub._stop_price == pytest.approx(92.0)


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(side="long", open_positions=[], state=(False, False, False, False))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.2},
    {"max_total_exposure_fraction": 1.5},
    {"long_stop_loss_pct": 0.05},
    {"short_stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_local_discovery():
    resolved = resolve_strategy(
        "dual_momentum_stance_stop_flip", strategies_root=Path(__file__).resolve().parents[2],
    )
    assert resolved.strategy_cls is CLS


if __name__ == "__main__":
    unittest.main()
