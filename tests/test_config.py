from pathlib import Path

import pytest
from mellum_bench.config import (
    Usage,
    add_usage,
    load_pricing,
    load_regimes,
    load_tasks,
    zero_usage,
)

ROOT = Path(__file__).resolve().parents[1]


class TestConfigLoaders:
    def test_loads_and_validates_the_5_tasks(self):
        tasks = load_tasks(str(ROOT / "config" / "tasks.yaml"))
        assert len(tasks) == 5
        assert {t.success.type for t in tasks} == {
            "set_subset",
            "keywords_all",
            "pairs_all",
            "value_and_source",
        }

    def test_loads_the_single_fair_run(self):
        regimes = load_regimes(str(ROOT / "config" / "regimes.yaml"))
        assert len(regimes) == 1
        assert regimes[0].id == "fair"
        assert regimes[0].drive_mode == "constrained_text"

    def test_prices_mellum_at_zero_and_claude_nonzero(self):
        p = load_pricing(str(ROOT / "config" / "pricing.yaml"))
        assert p.models["mellum2-local"].input_per_mtok == 0
        assert p.models["claude-opus-4-7"].output_per_mtok > 0


class TestConfigValidation:
    def test_throws_on_unknown_success_type(self, tmp_path):
        bad = tmp_path / "tasks.yaml"
        bad.write_text(
            "tasks:\n  - id: x\n    kind: context\n    depth: shallow\n    prompt: hi\n"
            "    fixtures: []\n    success:\n      type: nope\n"
        )
        with pytest.raises(Exception):
            load_tasks(str(bad))


class TestUsageHelpers:
    def test_adds_usage_component_wise_from_zero(self):
        u = add_usage(
            zero_usage(),
            Usage(input_tokens=10, output_tokens=5, cache_read_tokens=2, cache_creation_tokens=3, cost_usd=0.5),
        )
        assert u.input_tokens == 10
        assert u.cost_usd == pytest.approx(0.5, abs=1e-5)
