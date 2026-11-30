from __future__ import annotations

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from .qj_weight_runtime import QJWeightRuntime

class SignalChangeDefensiveMultiAssetConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_ids: tuple[InstrumentId, ...]
    bar_types: tuple[BarType, ...]
    warmup_days: PositiveInt = 400
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 1.0
    rebalance_bars: PositiveInt = 1

class SignalChangeDefensiveMultiAsset(QJWeightRuntime):
    mode = 'defensive'
    frequency = 'D'
