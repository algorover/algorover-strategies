import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.moving_average_crossover_rating import MovingAverageCrossoverRatingStrategy
from strategies.moving_average_crossover_rating import MovingAverageCrossoverRatingStrategyConfig
from strategies.moving_average_crossover_rating.strategy import RatingSignalModel
from strategies.moving_average_crossover_rating.strategy import _rating_direction


class MovingAverageCrossoverRatingStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = MovingAverageCrossoverRatingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            rsi_length=14,
            stoch_k=14,
            stoch_d=3,
            stoch_smooth=3,
            cci_length=20,
            momentum_length=10,
            macd_fast=12,
            macd_slow=27,
            adx_smoothing=14,
            di_length=14,
            bbp_ema_length=13,
            wpr_length=14,
            uo_length_1=7,
            uo_length_2=14,
            uo_length_3=28,
        )
        strategy = MovingAverageCrossoverRatingStrategy(config)
        self.assertEqual(strategy.config.macd_slow, 27)
        self.assertEqual(strategy.config.uo_length_3, 28)

    def test_signal_direction_matches_fmz_rating_sign(self) -> None:
        self.assertEqual(_rating_direction(0.01), 1)
        self.assertEqual(_rating_direction(-0.01), -1)
        self.assertEqual(_rating_direction(0.0), 0)

    def test_trending_bars_produce_source_direction(self) -> None:
        model = RatingSignalModel(
            rsi_length=14,
            stoch_k=14,
            stoch_d=3,
            stoch_smooth=3,
            cci_length=20,
            momentum_length=10,
            macd_fast=12,
            macd_slow=27,
            adx_smoothing=14,
            di_length=14,
            bbp_ema_length=13,
            wpr_length=14,
            uo_length_1=7,
            uo_length_2=14,
            uo_length_3=28,
        )
        snapshot = None
        for index in range(220):
            close = 100.0 + index
            snapshot = model.update(close - 0.5, close + 1.0, close - 1.0, close, 10.0)
        self.assertIsNotNone(snapshot)
        assert snapshot is not None
        self.assertEqual(_rating_direction(snapshot.rating), 1)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = MovingAverageCrossoverRatingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            **{
                key: value
                for key, value in strategy_data.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        MovingAverageCrossoverRatingStrategy(config)
        self.assertTrue(str(config.bar_type).startswith(str(config.instrument_id)))
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], strategy_data["bar_type"])
        self.assertGreaterEqual(config.warmup_days, 34)

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "moving_average_crossover_rating",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, MovingAverageCrossoverRatingStrategy)
        self.assertIs(descriptor.config_cls, MovingAverageCrossoverRatingStrategyConfig)

    def test_invalid_period_orders_are_rejected(self) -> None:
        base = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        }
        with self.assertRaisesRegex(ValueError, "macd_fast"):
            MovingAverageCrossoverRatingStrategy(
                MovingAverageCrossoverRatingStrategyConfig(**base, macd_fast=27, macd_slow=12),
            )
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            MovingAverageCrossoverRatingStrategy(
                MovingAverageCrossoverRatingStrategyConfig(
                    **base,
                    uo_length_1=14,
                    uo_length_2=7,
                    uo_length_3=28,
                ),
            )

# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide as _Side  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.moving_average_crossover_rating import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MovingAverageCrossoverRatingStrategy
_CFG = _module.MovingAverageCrossoverRatingStrategyConfig
_SLUG = "moving-average-crossover-rating"
_SIZER = "_quantity"
_LEGACY_NOTIONAL = 0.15013
_STOP_PARAMS = ("stop_loss_pct",)
_INVALID = [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05}]


def _preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


_INSTRUMENT = _preset()["strategy"]["instrument_id"]


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _CFG(**cfg)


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
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(_CLS, _SIZER)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    # Scale the budget so the rounded quantity is well above the 0.01 step.
    capital = max(cfg["initial_capital"], 1000.0 / cfg["order_fraction"])
    one = _size(_sizing_stub(initial_capital=capital, leverage=1.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=capital, leverage=2.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    _event(capsys)
    expected = capital * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


@_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _CLS(_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(_LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in _STOP_PARAMS:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@_pytest.mark.parametrize("overrides", _INVALID)
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))


def _value(v):
    return _NS(as_double=lambda: v)


def _market_bar(high, low, close, open_=None, volume=1.0):
    return _NS(bar_type=_BarType.from_str(_preset()["strategy"]["bar_type"]), high=_value(high),
               low=_value(low), close=_value(close), open=_value(close if open_ is None else open_),
               volume=_value(volume), ts_event=0)


def _orders(calls):
    return [c for c in calls if c[0] != "signal"]


_STOP_PCT = _preset()["strategy"]["stop_loss_pct"]
_BOUND = ("_stop_hit", "_latch_exit", "_reverse_to", "_try_deferred_entry", "_is_in_position",
          "on_position_closed", "on_order_canceled", "_risk_exit") + ()


def _stub(*, long=False, short=False, pending=False, signal=None, avg_px_open=100.0,
          open_positions=None):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending, "signal": signal}
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type=_market_bar(1, 1, 1).bar_type,
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT,
                      "bar_type": _market_bar(1, 1, 1).bar_type}),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in _BOUND:
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub._update_signal = lambda bar: state["signal"]
    return stub, calls, state


def _go_flat(state):
    state.update(long=False, short=False, positions=[])


def test_v3_signal_enters_from_flat_both_sides():
    stub, calls, _ = _stub(signal="LONG")
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("enter", _Side.BUY, 100.0)]
    stub, calls, _ = _stub(signal="SHORT")
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("enter", _Side.SELL, 100.0)]


def test_v3_same_side_signal_does_not_add_and_pending_blocks_entry():
    stub, calls, _ = _stub(long=True, signal="LONG")
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert not [c for c in calls if c[0] == "enter"]
    stub, calls, _ = _stub(pending=True, signal="LONG")
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert not [c for c in calls if c[0] == "enter"]


def test_v3_reversal_closes_first_and_opens_only_when_flat_without_pending():
    stub, calls, state = _stub(short=True, signal="LONG")
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", _INSTRUMENT, True) in calls
    assert not [c for c in calls if c[0] == "enter"]
    assert stub._deferred_entry == (_Side.BUY, 100.0)
    stub.on_position_closed(None)  # still short: must not open
    assert not [c for c in calls if c[0] == "enter"]
    _go_flat(state)
    state["pending"] = True
    stub.on_order_canceled(None)
    assert not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub.on_position_closed(None)
    assert _orders(calls)[-1] == ("enter", _Side.BUY, 100.0)
    assert stub._deferred_entry is None


def test_v3_long_stop_uses_actual_average_entry_boundary():
    edge = 100.0 * (100.0 - _STOP_PCT) / 100.0
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    _CLS.on_bar(stub, _market_bar(101.0, edge + 0.01, 100.0))
    assert _orders(calls) == []
    _CLS.on_bar(stub, _market_bar(101.0, edge, 100.0))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_short_stop_uses_actual_average_entry_boundary():
    edge = 100.0 * (100.0 + _STOP_PCT) / 100.0
    stub, calls, _ = _stub(short=True, avg_px_open=100.0)
    _CLS.on_bar(stub, _market_bar(edge - 0.01, 99.0, 100.0))
    assert _orders(calls) == []
    _CLS.on_bar(stub, _market_bar(edge, 99.0, 100.0))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_v3_stop_exit_does_not_enter_or_reverse_on_same_bar():
    edge = 100.0 * (100.0 - _STOP_PCT) / 100.0
    stub, calls, _ = _stub(long=True, signal="SHORT", avg_px_open=100.0)
    _CLS.on_bar(stub, _market_bar(101.0, edge - 1.0, edge))
    assert not [c for c in calls if c[0] == "enter"]
    assert stub._deferred_entry is None


def test_v3_restart_stop_rebuilt_from_average_entry():
    # No in-memory stop state after restart: the level comes from the cached avg_px_open.
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    _CLS.on_bar(stub, _market_bar(201.0, 200.0 * (100.0 - _STOP_PCT) / 100.0, 190.0))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_v3_restart_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(long=True, open_positions=[])
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True, signal="LONG")
    stub._exit_pending = True
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False
    assert _orders(calls)[-1] == ("enter", _Side.BUY, 100.0)


if __name__ == "__main__":
    unittest.main()
