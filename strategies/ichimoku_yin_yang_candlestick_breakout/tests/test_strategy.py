import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
import unittest
from types import SimpleNamespace

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ichimoku_yin_yang_candlestick_breakout import (
    IchimokuYinYangCandlestickBreakout,
)
from strategies.ichimoku_yin_yang_candlestick_breakout import (
    IchimokuYinYangCandlestickBreakoutConfig,
)
from strategies.ichimoku_yin_yang_candlestick_breakout import strategy as strategy_module
from strategies.ichimoku_yin_yang_candlestick_breakout.strategy import IchimokuYinYangCandlestickBreakout, IchimokuYinYangCandlestickBreakoutConfig

STRATEGY_CLASS = IchimokuYinYangCandlestickBreakout
CONFIG_CLASS = IchimokuYinYangCandlestickBreakoutConfig
LEGACY_NOTIONAL_FRACTION = 1.0


class StrategyTests(unittest.TestCase):
    def make_strategy(self) -> IchimokuYinYangCandlestickBreakout:
        config = IchimokuYinYangCandlestickBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        return IchimokuYinYangCandlestickBreakout(config)

    def test_source_defaults_construct(self) -> None:
        strategy = self.make_strategy()

        self.assertEqual(strategy.config.tenkan_period, 9)
        self.assertEqual(strategy.config.kijun_period, 26)
        self.assertEqual(strategy.config.senkou_b_period, 52)
        self.assertEqual(strategy.config.chikou_offset, 26)
        self.assertEqual(strategy.config.cloud_displacement, 26)
        self.assertEqual(strategy.config.take_profit_cash, 100.0)
        self.assertEqual(strategy.config.stop_loss_cash, 100.0)
        self.assertEqual(strategy.config.order_fraction, 1.0)

    def test_cloud_requires_source_warmup_and_detects_upward_cross(self) -> None:
        strategy = self.make_strategy()

        for _ in range(76):
            self.assertIsNone(strategy._advance_values(high=101.0, low=99.0, close=100.0))
        self.assertEqual(
            strategy._advance_values(high=101.0, low=99.0, close=100.0),
            (False, False),
        )
        self.assertEqual(
            strategy._advance_values(high=105.0, low=99.0, close=104.0),
            (True, False),
        )

    def test_cloud_detects_downward_cross(self) -> None:
        strategy = self.make_strategy()

        for _ in range(77):
            strategy._advance_values(high=101.0, low=99.0, close=100.0)
        self.assertEqual(
            strategy._advance_values(high=101.0, low=95.0, close=96.0),
            (False, True),
        )

    def test_cash_exit_distances_use_position_point_value(self) -> None:
        strategy = self.make_strategy()
        strategy.instrument = SimpleNamespace(multiplier=2.0)

        strategy._set_cash_exit(OrderSide.BUY, entry_price=100.0, quantity=5.0)
        self.assertEqual(strategy._take_profit_price, 110.0)
        self.assertEqual(strategy._stop_loss_price, 90.0)

        strategy._set_cash_exit(OrderSide.SELL, entry_price=100.0, quantity=5.0)
        self.assertEqual(strategy._take_profit_price, 90.0)
        self.assertEqual(strategy._stop_loss_price, 110.0)

    def test_package_exports_only_config_and_strategy(self) -> None:
        import strategies.ichimoku_yin_yang_candlestick_breakout as package

        self.assertEqual(
            package.__all__,
            [
                "IchimokuYinYangCandlestickBreakout",
                "IchimokuYinYangCandlestickBreakoutConfig",
            ],
        )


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


INSTRUMENT = "SOLUSDT-PERP.BINANCE"
BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, signal=None, avg_px_open=100.0,
              quantity=5.0, open_positions=None):
    calls = []
    positions = ([SimpleNamespace(avg_px_open=avg_px_open, quantity=quantity)]
                 if (long or short) else [])
    holder = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=SimpleNamespace(multiplier=1.0),
        config=SimpleNamespace(instrument_id=INSTRUMENT, take_profit_cash=100.0,
                               stop_loss_cash=100.0, allow_long=True, allow_short=True),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: holder["positions"]),
        _exit_pending=False, _deferred_entry=None, _take_profit_price=0.0, _stop_loss_price=0.0,
        _advance=lambda bar: signal,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_cash_exit_kind", "_set_cash_exit", "_clear_cash_exit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(IchimokuYinYangCandlestickBreakout, name), stub))
    return stub, calls, holder


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, holder = _bar_stub(short=True, signal=(True, False))
    IchimokuYinYangCandlestickBreakout.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    IchimokuYinYangCandlestickBreakout.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub._deferred_entry = (OrderSide.BUY, 101.0)
    holder["positions"] = []
    IchimokuYinYangCandlestickBreakout.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)


def test_cash_stop_rebuilt_from_actual_position_and_latches():
    # 100 cash / (5 x 1) = 20 price distance from the 100 average entry.
    stub, calls, _ = _bar_stub(long=True, signal=(False, False))
    IchimokuYinYangCandlestickBreakout.on_bar(stub, _market_bar(101.0, 80.01, 90.0))
    assert calls == []
    IchimokuYinYangCandlestickBreakout.on_bar(stub, _market_bar(101.0, 80.0, 90.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_short_rebuilds_cash_levels_from_avg_px_open():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=200.0, quantity=2.0, signal=None)
    IchimokuYinYangCandlestickBreakout.on_bar(stub, _market_bar(249.9, 199.0, 240.0))
    assert calls == []
    IchimokuYinYangCandlestickBreakout.on_bar(stub, _market_bar(250.0, 199.0, 240.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_take_profit_closes_without_latch():
    stub, calls, _ = _bar_stub(long=True, signal=(False, False))
    IchimokuYinYangCandlestickBreakout.on_bar(stub, _market_bar(120.0, 99.0, 119.0))
    assert calls == [("close", INSTRUMENT, True)] and stub._exit_pending is False


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[], signal=(False, False))
    IchimokuYinYangCandlestickBreakout.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signal=(True, False))
    stub._exit_pending = True
    IchimokuYinYangCandlestickBreakout.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    IchimokuYinYangCandlestickBreakout.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_cash": 0.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        IchimokuYinYangCandlestickBreakout(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
