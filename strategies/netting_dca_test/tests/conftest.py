"""在整套离线测试中保留 Nautilus 进程级日志句柄。"""

import pytest
from nautilus_trader.backtest.engine import BacktestEngine


@pytest.fixture(scope='session', autouse=True)
def keep_nautilus_log_guard():
    # 首个引擎拥有全局日志句柄；过早回收后再次初始化会中止原生进程。
    engine = BacktestEngine()
    try:
        yield
    finally:
        engine.dispose()
