# tests/live/test_live_config.py

from src.live.live_config import (
    DEFAULT_REFRESH_INTERVAL,
    DEFAULT_FLOW_TIMEOUT,
    DEFAULT_MAX_FLOWS,
    EVICTION_PERIOD_SECONDS,
    CAPTURE_STOP_TIMEOUT_SECONDS,
    DISPLAY_TOP_N_FLOWS,
)


class TestLiveConfigValues:
    def test_refresh_interval_in_range(self):
        assert 0.1 <= DEFAULT_REFRESH_INTERVAL <= 60.0

    def test_flow_timeout_in_range(self):
        assert 1 <= DEFAULT_FLOW_TIMEOUT <= 3600

    def test_max_flows_in_range(self):
        assert 1 <= DEFAULT_MAX_FLOWS <= 1_000_000

    def test_eviction_period_in_range(self):
        assert 1 <= EVICTION_PERIOD_SECONDS <= 3600

    def test_stop_timeout_in_range(self):
        assert 1 <= CAPTURE_STOP_TIMEOUT_SECONDS <= 60

    def test_display_top_n_positive(self):
        assert DISPLAY_TOP_N_FLOWS > 0

    def test_config_does_not_import_src_config(self):
        import importlib, sys
        # Ensure src.config is NOT a dependency of live_config
        mod = importlib.import_module("src.live.live_config")
        # src.config should not be imported as a side-effect
        # (we cannot guarantee it was never imported elsewhere, so just
        # check that live_config has no reference to src.config in its globals)
        assert "config" not in vars(mod) or getattr(vars(mod).get("config", None), "__name__", "") != "src.config"
