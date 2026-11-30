import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_255_macd_reversal import (
    Ema255MacdReversal,
    Ema255MacdReversalConfig,
)
from strategies.ema_255_macd_reversal.strategy import (
    _entry_sides,
    _swing_exit_prices,
)


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = Ema255MacdReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"
            ),
            trade_reverse=False,
            ema_reverse_entry=True,
            ema_length=255,
            ema_expander=5.0,
            macd_multiplier=1,
            use_swing_exits=True,
            swing_lookback=20,
            sl_expander=0.0,
            tp_expander=0.0,
        )
        Ema255MacdReversal(config)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = Ema255MacdReversalConfig(
            **strategy,
        )
        Ema255MacdReversal(config)
        self.assertEqual(str(config.instrument_id), strategy["instrument_id"])
        self.assertEqual(str(config.bar_type), strategy["bar_type"])
        self.assertEqual(
            payload["backtest"]["markets"][0]["bar_type"],
            strategy["bar_type"],
        )

    def test_default_signal_direction_matches_source(self):
        long_side, short_side = _entry_sides(
            close=130.0,
            ema=100.0,
            atr=5.0,
            ema_expander=5.0,
            ema_reverse_entry=True,
            prev_macd=-1.0,
            prev_signal=0.0,
            macd=1.0,
            signal=0.0,
            trade_reverse=False,
        )
        self.assertEqual(long_side, OrderSide.BUY)
        self.assertIsNone(short_side)

        long_side, short_side = _entry_sides(
            close=70.0,
            ema=100.0,
            atr=5.0,
            ema_expander=5.0,
            ema_reverse_entry=True,
            prev_macd=1.0,
            prev_signal=0.0,
            macd=-1.0,
            signal=0.0,
            trade_reverse=False,
        )
        self.assertIsNone(long_side)
        self.assertEqual(short_side, OrderSide.SELL)

    def test_trade_reverse_swaps_order_side(self):
        long_side, _ = _entry_sides(
            close=130.0,
            ema=100.0,
            atr=5.0,
            ema_expander=5.0,
            ema_reverse_entry=True,
            prev_macd=-1.0,
            prev_signal=0.0,
            macd=1.0,
            signal=0.0,
            trade_reverse=True,
        )
        self.assertEqual(long_side, OrderSide.SELL)

    def test_swing_exit_formulas_match_source(self):
        self.assertEqual(
            _swing_exit_prices(
                side=OrderSide.BUY,
                entry=100.0,
                swing_low=90.0,
                swing_high=110.0,
                sl_expander=0.0,
                tp_expander=0.0,
            ),
            (90.0, 110.0),
        )
        self.assertEqual(
            _swing_exit_prices(
                side=OrderSide.SELL,
                entry=100.0,
                swing_low=90.0,
                swing_high=110.0,
                sl_expander=0.0,
                tp_expander=0.0,
            ),
            (110.0, 90.0),
        )


# --- V3 header -----------------------------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from strategies.ema_255_macd_reversal import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
Strategy = strategy_module.Ema255MacdReversal
CONFIG_CLS = strategy_module.Ema255MacdReversalConfig
SIZE_METHOD = "_qty"
SLUG = "ema-255-macd-reversal"
LEGACY_NOTIONAL = 1.0
STOP_PARAM = "stop_loss_pct"
INVALID = [{'order_fraction': 1.0, 'max_total_exposure_fraction': 0.5}, {'stop_loss_pct': 0.05}, {'stop_loss_pct': 100.0}, {'max_total_exposure_fraction': 1.5}, {'sl_expander': -0.1}]




# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAM (stop parameter name).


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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions[STOP_PARAM]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds

BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _stub(*, long=False, short=False, pending=False, side=None, avg_px_open=100.0,
          open_positions=None, use_swing_exits=False):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions, "advanced": []}
    stub = SimpleNamespace(
        id="S-1", bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0,
                               use_swing_exits=use_swing_exits, sl_expander=0.0, tp_expander=0.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _entry_price=0.0, _stop_price=0.0, _take_profit_price=0.0,
        _lows=[90.0, 95.0], _highs=[110.0, 105.0],
        _advance=lambda bar, trade: state["advanced"].append(trade) or (side if trade else None),
        _has_pending=lambda: pending,
        _qty=lambda price: 1.0,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order.side)),
        order_factory=SimpleNamespace(market=lambda instrument_id, order_side, quantity:
                                      SimpleNamespace(side=order_side)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_open", "_reset_position_state"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(short=True, side=OrderSide.BUY, use_swing_exits=True)
    Strategy.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0, 90.0, 112.0)
    state["positions"] = []
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("submit", OrderSide.BUY)
    assert (stub._entry_price, stub._stop_price, stub._take_profit_price) == (101.0, 90.0, 112.0)


def test_deferred_reversal_not_opened_while_exposed_or_pending():
    stub, calls, _ = _stub(short=True, side=OrderSide.BUY)
    Strategy.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "submit"]
    stub2, calls2, state2 = _stub(short=True, side=OrderSide.BUY)
    Strategy.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "submit"]


def test_stop_loss_backstop_latches_without_reversal():
    stub, calls, state = _stub(long=True, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(101.0, 95.01, 96.0))
    assert calls == []
    stub, calls, state = _stub(long=True, side=OrderSide.SELL, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    assert state["advanced"] == [False]


def test_short_backstop_uses_actual_average_entry():
    stub, calls, _ = _stub(short=True, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(104.99, 99.0, 104.0))
    assert calls == []
    Strategy.on_bar(stub, _market_bar(105.0, 99.0, 104.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_swing_exit_latches_and_resets_levels():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0, use_swing_exits=True)
    stub._entry_price, stub._stop_price, stub._take_profit_price = 100.0, 97.0, 110.0
    Strategy.on_bar(stub, _market_bar(101.0, 97.0, 98.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._entry_price == 0.0 and stub._exit_pending is True


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _stub(pending=True, side=OrderSide.BUY)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "submit"]
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("submit", OrderSide.BUY)


def test_rejected_sizing_clears_frozen_levels():
    stub, calls, _ = _stub(side=OrderSide.BUY, use_swing_exits=True)
    stub._qty = lambda price: None
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [] and stub._entry_price == 0.0 and stub._stop_price == 0.0


if __name__ == "__main__":
    unittest.main()
