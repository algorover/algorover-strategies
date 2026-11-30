import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.elliott_wave_200_sma import ElliottWave200Sma
from strategies.elliott_wave_200_sma import ElliottWave200SmaConfig
from strategies.elliott_wave_200_sma.strategy import target_position
from strategies.elliott_wave_200_sma.strategy import wave_patterns


class ElliottWave200SmaTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair(self) -> None:
        import strategies.elliott_wave_200_sma as package

        self.assertEqual(
            package.__all__,
            ["ElliottWave200Sma", "ElliottWave200SmaConfig"],
        )
        self.assertTrue(issubclass(ElliottWave200SmaConfig, StrategyConfig))
        self.assertTrue(issubclass(ElliottWave200Sma, Strategy))

    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = ElliottWave200SmaConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"
            ),
            initial_capital=100000.0,
            order_fraction=0.00061133,
        )
        self.assertEqual(config.sma_period, 200)
        self.assertEqual(config.stop_loss_pct, 10.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        ElliottWave200SmaConfig(
            **{
                **strategy,
                "instrument_id": InstrumentId.from_str(strategy["instrument_id"]),
                "bar_type": BarType.from_str(strategy["bar_type"]),
            }
        )

    def test_discovery_resolves_strategy(self) -> None:
        resolved = resolve_strategy(
            "elliott_wave_200_sma", strategies_root=Path(__file__).resolve().parents[2]
        )
        self.assertIs(resolved.strategy_cls, ElliottWave200Sma)
        self.assertIs(resolved.config_cls, ElliottWave200SmaConfig)

    def test_wave_patterns_use_prior_bars_in_source_index_order(self) -> None:
        bullish_history = (
            (15.0, 8.0),
            (13.0, 7.0),
            (12.0, 6.0),
            (10.0, 5.0),
            (9.0, 4.0),
        )
        self.assertEqual(wave_patterns(bullish_history), (True, False))

        bearish_history = (
            (8.0, 1.0),
            (7.0, 2.0),
            (9.0, 3.0),
            (10.0, 4.0),
            (11.0, 5.0),
        )
        self.assertEqual(wave_patterns(bearish_history), (False, True))

    def test_entry_filters_and_opposite_pattern_exits(self) -> None:
        self.assertEqual(target_position(0, True, False, 101.0, 100.0), 1)
        self.assertEqual(target_position(0, True, False, 100.0, 100.0), 0)
        self.assertEqual(target_position(0, False, True, 99.0, 100.0), -1)
        self.assertEqual(target_position(0, False, True, 100.0, 100.0), 0)
        self.assertEqual(target_position(1, False, True, 101.0, 100.0), 0)
        self.assertEqual(target_position(-1, True, False, 99.0, 100.0), 0)

    def test_valid_opposite_entry_reverses_and_dual_pattern_flattens(self) -> None:
        self.assertEqual(target_position(1, False, True, 99.0, 100.0), -1)
        self.assertEqual(target_position(-1, True, False, 101.0, 100.0), 1)
        self.assertEqual(target_position(1, True, True, 101.0, 100.0), 0)
        self.assertEqual(target_position(-1, True, True, 99.0, 100.0), 0)



# --- Strategy Refactor V3 contract -------------------------------------------------

import json
from pathlib import Path
import ast as _ast
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest

from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.elliott_wave_200_sma import strategy as _module
from strategies.elliott_wave_200_sma.strategy import ElliottWave200Sma as _Strategy
from strategies.elliott_wave_200_sma.strategy import ElliottWave200SmaConfig as _Config

_PACKAGE = Path(__file__).resolve().parents[1]
_SLUG = "elliott-wave-200-sma"


def _v3_preset() -> dict:
    return json.loads((_PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=0.01,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    capital = cfg["initial_capital"] * 1000.0
    one = _size(_sizing_stub(initial_capital=capital, leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=capital, leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = capital * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


@_pytest.mark.parametrize("kind", ["position", "reservation"])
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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


@_pytest.mark.parametrize("overrides", [{"order_fraction": 0.001}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((_PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.00061133)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


_BAR = _BarType.from_str("HYPEUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
_INSTRUMENT = "HYPEUSDT-PERP.BINANCE"


def _market_bar(high, low, close):
    return _NS(bar_type=_BAR, high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low),
               close=_NS(as_double=lambda: close))


def _stop_stub(*, long=False, short=False, avg_px_open=100.0, open_positions=None, pending=False):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = _NS(
        id="S-1", instrument=object(),
        config=_NS(instrument_id=_INSTRUMENT, bar_type=_BAR, stop_loss_pct=10.0),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        _advance=lambda bar: None,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order)),
        _enter=lambda *args: calls.append(("enter",) + args),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _signal_stub(signal, **kwargs):
    """signal: BUY -> bullish above SMA, SELL -> bearish below SMA, None -> flat target."""
    stub, calls, state = _stop_stub(**kwargs)
    if signal == _OrderSide.BUY:
        stub._advance = lambda bar: (True, False, bar.close.as_double(), bar.close.as_double() - 1.0)
    elif signal == _OrderSide.SELL:
        stub._advance = lambda bar: (False, True, bar.close.as_double(), bar.close.as_double() + 1.0)
    else:
        stub._advance = lambda bar: (True, True, bar.close.as_double(), bar.close.as_double())
    return stub, calls, state


def test_exit_latch_closes_reduce_only_until_flat_without_pending():
    stub, calls, state = _stop_stub(long=True)
    assert stub._latch_exit(True) is True
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["pending"] = True
    assert stub._latch_exit(False) is True and stub._exit_pending is True
    state["pending"] = False
    assert stub._latch_exit(False) is False and stub._exit_pending is False


def test_stop_hit_uses_actual_average_entry_with_scaled_boundaries():
    stub, _, _ = _stop_stub(long=True, avg_px_open=100.0)
    assert stub._stop_hit(101.0, 90.01, is_long=True) is False
    assert stub._stop_hit(101.0, 90.0, is_long=True) is True
    stub2, _, _ = _stop_stub(short=True, avg_px_open=100.0)
    assert stub2._stop_hit(109.99, 99.0, is_long=False) is False
    assert stub2._stop_hit(110.0, 99.0, is_long=False) is True
    stub3, _, _ = _stop_stub(long=True, open_positions=[])
    assert stub3._stop_hit(101.0, 99.0, is_long=True) is True


def test_flat_entry_goes_through_sizing_path():
    stub, calls, _ = _signal_stub(_OrderSide.BUY)
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", _OrderSide.BUY, 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _signal_stub(_OrderSide.BUY, short=True)
    _Strategy.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry == (_OrderSide.BUY, 101.0)
    state["positions"] = []
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


def test_reversal_not_opened_while_opposite_side_open_or_pending():
    stub, calls, _ = _signal_stub(_OrderSide.SELL, long=True)
    _Strategy.on_bar(stub, _market_bar(102.0, 98.0, 99.0))
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _signal_stub(_OrderSide.SELL, long=True)
    _Strategy.on_bar(stub2, _market_bar(102.0, 98.0, 99.0))
    state2["positions"] = []
    state2["pending"] = True
    _Strategy.on_position_closed(stub2, _NS(instrument_id=_INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_dual_pattern_flat_target_closes_without_entry():
    stub, calls, _ = _signal_stub(None, long=True)
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry is None


def test_stop_loss_cancels_and_closes_reduce_only_without_reversal():
    stub, calls, _ = _signal_stub(_OrderSide.SELL, long=True, avg_px_open=100.0)
    _Strategy.on_bar(stub, _market_bar(101.0, 89.9, 90.5))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_latched_exit_blocks_entries_until_flat_without_pending():
    stub, calls, state = _signal_stub(_OrderSide.BUY, pending=True)
    stub._exit_pending = True
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _OrderSide.BUY, 100.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _signal_stub(_OrderSide.BUY, long=True)
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
