import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.three_factor_price_oscillation import (
    ThreeFactorPriceOscillation,
    ThreeFactorPriceOscillationConfig,
)


class StrategyTests(unittest.TestCase):
    def make_strategy(self, **overrides) -> ThreeFactorPriceOscillation:
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str(
                "BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"
            ),
        }
        values.update(overrides)
        return ThreeFactorPriceOscillation(ThreeFactorPriceOscillationConfig(**values))

    def test_source_defaults_construct_explicitly(self) -> None:
        strategy = self.make_strategy(
            signal_bias=0.26,
            macd_bias=0.7,
            short_lookback=3,
            long_lookback=6,
            take_profit=2.0,
            stop_loss=0.7,
        )
        self.assertEqual(strategy.config.short_lookback, 3)
        self.assertEqual(strategy.config.long_lookback, 6)
        self.assertAlmostEqual(strategy.config.take_profit, 2.0)
        self.assertAlmostEqual(strategy.config.stop_loss, 0.7)

    def test_signal_helper_preserves_short_direction(self) -> None:
        strategy = self.make_strategy(macd_bias=0.01)
        result = None
        for index in range(80):
            close = 100.0 + 0.01 * index * index
            result = strategy._advance_values(
                open_=close - 0.05,
                high=close + 0.1,
                low=close - 0.1,
                close=close,
                volume=100.0,
                trade=True,
            )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result.short_macd_extension)

    def test_absolute_exit_distances_for_both_sides(self) -> None:
        strategy = self.make_strategy()
        strategy._entry_price = 100.0

        class PriceValue:
            def __init__(self, value: float) -> None:
                self.value = value

            def as_double(self) -> float:
                return self.value

        class TestBar:
            high = PriceValue(102.0)
            low = PriceValue(99.5)

        bar = TestBar()
        self.assertTrue(strategy._exit_reached(bar, is_long=True, is_short=False))
        self.assertTrue(strategy._exit_reached(bar, is_long=False, is_short=True))

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = ThreeFactorPriceOscillationConfig(
            **{
                **strategy_values,
                "instrument_id": InstrumentId.from_str(strategy_values["instrument_id"]),
                "bar_type": BarType.from_str(strategy_values["bar_type"]),
            }
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], strategy_values["bar_type"])
        self.assertGreater(config.warmup_days, 0)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.three_factor_price_oscillation import strategy as _module
from strategies.three_factor_price_oscillation.strategy import ThreeFactorPriceOscillation as _Strategy
from strategies.three_factor_price_oscillation.strategy import ThreeFactorPriceOscillationConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "three-factor-price-oscillation"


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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss": 0.001},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
            assert venue["starting_balance"] == strategy.config.initial_capital
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Source sizing mapping: fixed quantity 1 SOL x SOLUSDT 1d median 75.065 (2026-05-22..2026-08-20) = 75.065 notional.
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == \
        pytest.approx(100000 * 1 * 0.00075065)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert [d["name"] for d in manifest["parameter_definitions"]] == list(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- reversal, stop, restart and latch behaviour -----------------------------------

_INSTR = "X-PERP.BINANCE"
_SL = _v3_preset()["strategy"]["stop_loss"]
_Sig = _module.OscillationSignals
_NONE = _Sig(False, False, False)
_LONG = _Sig(False, True, False)
_SHORT = _Sig(False, False, True)


def _mbar(high=100.1, low=99.9, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close))


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=_NONE):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "signal": signal,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type="BT", _entry_price=None,
        config=_NS(instrument_id=_INSTR, bar_type="BT", stop_loss=_SL, take_profit=2.0),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _advance=lambda bar, trade: live["signal"],
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("open", side, price)),
    )
    for name in ("_exit_reached", "_latch_exit", "_is_flat", "_target"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _opens(calls):
    return [c for c in calls if c[0] == "open"]


def test_flat_signal_opens_through_sizing_path():
    stub, calls, live = _stub(signal=_LONG)
    _Strategy.on_bar(stub, _mbar())
    assert _opens(calls) == [("open", _Side.BUY, 100.0)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _stub(long=True, signal=_SHORT)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)] and stub._deferred_entry == (_Side.SELL, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))  # still long -> no entry
    assert not _opens(calls)
    _flat(live)
    live["pending"] = True
    stub._deferred_entry = (_Side.SELL, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert not _opens(calls)
    live["pending"] = False
    stub._deferred_entry = (_Side.SELL, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert _opens(calls) == [("open", _Side.SELL, 100.0)]


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _stub(long=True, signal=_LONG)
    _Strategy.on_bar(stub, _mbar(low=100.0 - _SL + 0.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(low=100.0 - _SL))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _opens(calls)
    live["pending"] = False
    live["signal"] = _NONE
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and not _opens(calls)


def test_short_stop_uses_bar_high():
    stub, calls, live = _stub(short=True, signal=_SHORT)
    _Strategy.on_bar(stub, _mbar(high=100.0 + _SL - 0.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=100.0 + _SL))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_exit_levels_from_avg_px_open():
    stub, calls, live = _stub(long=True, avg=200.0)
    assert stub._entry_price is None
    _Strategy.on_bar(stub, _mbar(high=200.1, low=200.0 - _SL + 0.01, close=200.0))
    assert calls == [] and stub._entry_price == 200.0
    _Strategy.on_bar(stub, _mbar(high=200.1, low=200.0 - _SL, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, live = _stub(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
