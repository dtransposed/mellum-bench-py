from pathlib import Path

from mellum_bench.tasks import by_depth, load_task_list, read_fixtures, render_corpus

ROOT = Path(__file__).resolve().parents[1]


class TestTaskLoadingAndOrdering:
    tasks = load_task_list(str(ROOT / "config" / "tasks.yaml"))

    def test_returns_tasks_ordered_shallow_to_deep(self):
        rank = {"shallow": 0, "medium": 1, "deep": 2}
        depths = [t.depth for t in self.tasks]
        for i in range(1, len(depths)):
            assert rank[depths[i]] >= rank[depths[i - 1]]

    def test_by_depth_does_not_mutate_its_input(self):
        arr = list(reversed(self.tasks))
        snapshot = [t.id for t in arr]
        by_depth(arr)
        assert [t.id for t in arr] == snapshot

    def test_reads_fixture_files_referenced_by_a_task(self):
        t1 = next(t for t in self.tasks if t.id == "t1-signatures")
        files = read_fixtures(t1, str(ROOT))
        paths = [f.path for f in files]
        assert "fixtures/repo/src/auth.ts" in paths
        assert "verifyToken" in next(f for f in files if f.path.endswith("auth.ts")).content

    def test_renders_a_labeled_corpus_block(self):
        t2 = next(t for t in self.tasks if t.id == "t2-changelog")
        rendered = render_corpus(read_fixtures(t2, str(ROOT)))
        assert "===== FILE: fixtures/repo/CHANGELOG.md =====" in rendered
        assert "rate limit" in rendered
