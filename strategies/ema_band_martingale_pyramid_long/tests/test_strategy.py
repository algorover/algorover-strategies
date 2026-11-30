import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_band_martingale_pyramid_long import (
    EmaBandMartingalePyramidLong,
    EmaBandMartingalePyramidLongConfig,
)
from strategies.ema_band_martingale_pyramid_long.strategy import (
    ema_band_buy_signal,
    martingale_add_limit,
    scaled_take_profit_price,
)


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 0.2:.2f}"),
        high=Price.from_str(f"{close + 0.5:.2f}"),
        low=Price.from_str(f"{close - 0.5:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = EmaBandMartingalePyramidLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = EmaBandMartingalePyramidLong(config)
        self.assertEqual(strategy.config.ema1_period, 55)

    def test_helpers(self) -> None:
        self.assertTrue(ema_band_buy_signal(close=90.0, ema1=100.0, ema2=110.0, buy_level_pct=1.0))
        self.assertAlmostEqual(martingale_add_limit(100.0, 1, 2.0), 98.0)
        self.assertAlmostEqual(martingale_add_limit(100.0, 2, 2.0), 96.0)
        self.assertAlmostEqual(scaled_take_profit_price(100.0, 3.0, 2), 101.5)

    def test_advance_numeric_path(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        strategy = EmaBandMartingalePyramidLong(
            EmaBandMartingalePyramidLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=bar_type,
            ),
        )
        close = 100.0
        for index in range(100):
            close += 0.1
            strategy._advance(_bar(bar_type, close, index), trade=False)
        self.assertTrue(strategy._ema1.initialized)
        self.assertTrue(strategy._ema2.initialized)


if __name__ == "__main__":
    unittest.main()


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.ema_band_martingale_pyramid_long import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
SIGNAL_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return EmaBandMartingalePyramidLongConfig(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=0.01,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = EmaBandMartingalePyramidLong._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def _leg_notional(cfg) -> float:
    return cfg.initial_capital * cfg.leverage * cfg.order_fraction


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    three = _size(_sizing_stub(leverage=3.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / 200.0, abs=0.01)
    assert float(three) == pytest.approx(3 * cfg["initial_capital"] * cfg["order_fraction"] / 200.0, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "ema-band-martingale-pyramid-long"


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


def test_last_allowed_leg_succeeds_and_next_leg_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    legs = cfg.max_open_orders
    # Five filled legs (or four filled plus one reserved) leave room for the sixth.
    assert _size(stub, gross=(legs - 1) * _leg_notional(cfg)) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=(legs - 2) * _leg_notional(cfg), reserved=_leg_notional(cfg)) is not None
    _event(capsys)
    # With all six legs live, a seventh leg exceeds the envelope.
    assert _size(stub, gross=legs * _leg_notional(cfg)) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert _size(stub, gross=(legs - 1) * _leg_notional(cfg), reserved=_leg_notional(cfg)) is None
    _event(capsys)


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
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=_price(high), low=_price(low), close=_price(close))


def _bar_stub(*, long=False, legs=0, avg=100.0, qty=None, pending=False, ema=(110.0, 120.0),
              strategy_positions=None):
    calls = []
    cfg = _preset()["strategy"]
    if qty is None:
        qty = legs * cfg["initial_capital"] * cfg["order_fraction"] / avg
    positions = [SimpleNamespace(avg_px_open=avg, quantity=qty)] if long else []
    state = {"positions": positions, "long": long, "pending": pending}
    strat_positions = positions if strategy_positions is None else strategy_positions
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR,
        instrument=SimpleNamespace(multiplier=1.0),
        config=SimpleNamespace(**{**cfg, "instrument_id": INSTRUMENT}),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: (
            strat_positions if "strategy_id" in kw else state["positions"])),
        _ema1=SimpleNamespace(value=ema[0]), _ema2=SimpleNamespace(value=ema[1]),
        _open_legs=legs, _exit_pending=False,
        _advance=lambda bar, trade: True,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda price: calls.append(("enter", price)) or True,
    )
    for name in ("_stop_hit", "_latch_exit", "_rebuild_legs", "_average_entry_price", "_reset_cycle"):
        setattr(stub, name, MethodType(getattr(EmaBandMartingalePyramidLong, name), stub))
    return stub, calls, state


def test_flat_band_dip_enters_one_leg():
    stub, calls, _ = _bar_stub()
    EmaBandMartingalePyramidLong.on_bar(stub, _market_bar(100.0, 98.0, 99.0))
    assert calls == [("enter", 99.0)] and stub._open_legs == 1


def test_add_leg_until_max_then_no_more():
    stub, calls, _ = _bar_stub(long=True, legs=5, avg=100.0)
    # Five legs open: the add limit is avg * (1 - 2*2/100) = 96.
    EmaBandMartingalePyramidLong.on_bar(stub, _market_bar(97.0, 96.0, 96.5))
    assert calls == [("enter", 96.5)] and stub._open_legs == 6
    EmaBandMartingalePyramidLong.on_bar(stub, _market_bar(97.0, 91.0, 91.5))
    assert calls == [("enter", 96.5)] and stub._open_legs == 6


def test_rejected_add_does_not_count_a_leg():
    stub, calls, _ = _bar_stub(long=True, legs=2, avg=100.0)
    stub._submit_entry = lambda price: False
    EmaBandMartingalePyramidLong.on_bar(stub, _market_bar(97.0, 95.0, 96.0))
    assert stub._open_legs == 2


def test_stop_closes_reduce_only_and_latches_without_entry():
    stub, calls, _ = _bar_stub(long=True, legs=6, avg=100.0)
    EmaBandMartingalePyramidLong.on_bar(stub, _market_bar(95.0, 90.01, 91.0))
    assert ("close", INSTRUMENT, True) not in calls
    stub2, calls2, state2 = _bar_stub(long=True, legs=6, avg=100.0)
    EmaBandMartingalePyramidLong.on_bar(stub2, _market_bar(95.0, 90.0, 91.0))
    assert calls2 == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub2._exit_pending is True
    # Still pending after the position is gone: keep latching, no entry.
    state2.update(long=False, positions=[], pending=True)
    EmaBandMartingalePyramidLong.on_bar(stub2, _market_bar(95.0, 89.0, 89.5))
    assert stub2._exit_pending is True and not [c for c in calls2 if c[0] == "enter"]
    state2["pending"] = False
    EmaBandMartingalePyramidLong.on_bar(stub2, _market_bar(95.0, 89.0, 89.5))
    assert stub2._exit_pending is False and stub2._open_legs == 1


def test_net_long_without_strategy_position_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, legs=1, strategy_positions=[])
    EmaBandMartingalePyramidLong.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_take_profit_closes_actual_position_reduce_only():
    stub, calls, _ = _bar_stub(long=True, legs=2, avg=100.0)
    # tp = 100 * (1 + 3 / (100 * 2)) = 101.5
    EmaBandMartingalePyramidLong.on_bar(stub, _market_bar(101.5, 100.5, 101.0))
    assert calls[0] == ("close", INSTRUMENT, True) and stub._open_legs == 0


def test_restart_with_position_rebuilds_legs_and_keeps_avg_stop():
    stub, calls, _ = _bar_stub(long=True, legs=0, avg=100.0, qty=None)
    cfg = _preset()["strategy"]
    stub.cache.positions_open = lambda **kw: [SimpleNamespace(
        avg_px_open=100.0, quantity=3 * cfg["initial_capital"] * cfg["order_fraction"] / 100.0)]
    EmaBandMartingalePyramidLong.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert stub._open_legs == 3 and not calls
    EmaBandMartingalePyramidLong.on_bar(stub, _market_bar(95.0, 90.0, 91.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_shutdown_cancels_and_closes_reduce_only():
    calls = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT), signal_bar_type=SIGNAL_BAR,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        unsubscribe_bars=lambda b: calls.append(("unsubscribe", b)),
    )
    EmaBandMartingalePyramidLong.on_stop(stub)
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.07},
    {"max_open_orders": 7},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.1},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EmaBandMartingalePyramidLong(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = EmaBandMartingalePyramidLong(_config())
    c = strategy.config
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert c.initial_capital == venue["starting_balance"]
    assert c.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"]["venue_variants"].values():
        for v in variant["venues"].values():
            assert v["default_leverage"] == c.leverage
            assert v["starting_balance"] == c.initial_capital
    # Legacy per-leg sizing: notional_fraction 0.3 / 2^(6-1).
    assert c.order_fraction == pytest.approx(0.009375)
    assert c.order_fraction * c.max_open_orders <= c.max_total_exposure_fraction <= 1
    definitions = {d["name"] for d in manifest["parameter_definitions"]}
    assert definitions == set(preset["strategy"])
    assert {"position_control", "risk_exit"} <= {r["kind"] for r in manifest["risk_controls"]}
