from mellum_bench.config import SuccessSpec
from mellum_bench.scoring.deterministic import normalize_answer, score_deterministic
from pydantic import TypeAdapter

_SPEC = TypeAdapter(SuccessSpec)


def spec(d: dict):
    return _SPEC.validate_python(d)


class TestNormalizeAnswer:
    def test_extracts_the_answer_region(self):
        assert normalize_answer("blah\n<answer>the result</answer>\ntrailing") == "the result"

    def test_strips_think_reasoning_when_no_answer_tags(self):
        assert normalize_answer("<think>lots of reasoning</think> final") == "final"

    def test_uses_the_last_answer_if_several(self):
        assert normalize_answer("<answer>draft</answer> ... <answer>final</answer>") == "final"


class TestScoresOnlyAnswerRegion:
    def test_passes_when_keywords_inside_answer_even_with_noisy_thinking(self):
        out = (
            "<think>1.0.0 mentioned only in reasoning</think>\n"
            "<answer>1.0.0 initial release; 2.0.0 breaking; 1.1.0 rate limit</answer>"
        )
        r = score_deterministic(
            out,
            spec(
                {
                    "type": "keywords_all",
                    "required": ["1.0.0", "1.1.0", "2.0.0", "initial release", "rate limit", "breaking"],
                }
            ),
        )
        assert r.passed is True

    def test_fails_when_required_keyword_only_in_stripped_reasoning(self):
        out = "<think>the fix is in auth.ts</think>\n<answer>something unrelated</answer>"
        r = score_deterministic(out, spec({"type": "keywords_all", "required": ["auth.ts"]}))
        assert r.passed is False


class TestSetSubset:
    golden = ["hashPassword", "verifyToken", "AuthError"]

    def test_passes_when_all_golden_present_extras_tolerated(self):
        r = score_deterministic(
            "<answer>hashPassword\nverifyToken\nAuthError\nsomethingExtra</answer>",
            spec({"type": "set_subset", "golden": self.golden}),
        )
        assert r.passed is True

    def test_fails_when_a_golden_identifier_is_missing(self):
        r = score_deterministic(
            "hashPassword verifyToken", spec({"type": "set_subset", "golden": self.golden})
        )
        assert r.passed is False
        assert "AuthError" in r.detail


class TestSetEquals:
    golden = ["hashPassword", "verifyToken", "AuthError"]

    def test_passes_on_exact_one_per_line_list(self):
        r = score_deterministic(
            "hashPassword\nverifyToken\nAuthError", spec({"type": "set_equals", "golden": self.golden})
        )
        assert r.passed is True

    def test_ignores_prose_markdown_noise_words(self):
        r = score_deterministic(
            "Here are the exported functions:\n- hashPassword\n- verifyToken\n- AuthError",
            spec({"type": "set_equals", "golden": self.golden}),
        )
        assert r.passed is True

    def test_fails_when_identifier_missing(self):
        r = score_deterministic(
            "hashPassword\nverifyToken", spec({"type": "set_equals", "golden": self.golden})
        )
        assert r.passed is False
        assert "AuthError" in r.detail

    def test_fails_on_hallucinated_extra_identifier(self):
        r = score_deterministic(
            "hashPassword\nverifyToken\nAuthError\nbogusExtra",
            spec({"type": "set_equals", "golden": self.golden}),
        )
        assert r.passed is False
        assert "bogusExtra" in r.detail


class TestKeywordsAll:
    def test_passes_when_all_keywords_present_within_line_limit(self):
        r = score_deterministic(
            "v1.0.0 initial release\nv2.0.0 breaking change",
            spec({"type": "keywords_all", "required": ["1.0.0", "initial release", "breaking"], "max_lines": 8}),
        )
        assert r.passed is True

    def test_fails_when_a_keyword_missing(self):
        r = score_deterministic(
            "1.0.0 only", spec({"type": "keywords_all", "required": ["1.0.0", "breaking"]})
        )
        assert r.passed is False
        assert "breaking" in r.detail

    def test_fails_when_over_the_line_limit(self):
        r = score_deterministic(
            "a\nb\nc", spec({"type": "keywords_all", "required": ["a"], "max_lines": 2})
        )
        assert r.passed is False
        assert "too many lines" in r.detail


class TestPairsAll:
    required = [{"file": "users.ts", "symbol": "hashPassword"}, {"file": "db.ts", "symbol": "verifyToken"}]

    def test_passes_when_each_pair_on_a_line(self):
        r = score_deterministic(
            "users.ts: hashPassword\ndb.ts: verifyToken",
            spec({"type": "pairs_all", "required": self.required}),
        )
        assert r.passed is True

    def test_fails_when_a_pair_split_across_lines(self):
        r = score_deterministic(
            "users.ts\nhashPassword\ndb.ts: verifyToken",
            spec({"type": "pairs_all", "required": self.required}),
        )
        assert r.passed is False
        assert "users.ts:hashPassword" in r.detail


class TestValueAndSource:
    s = {"type": "value_and_source", "value": "debug", "source_keyword": "env"}

    def test_passes_when_value_and_source_cited(self):
        assert score_deterministic("Effective log_level is debug, set in env.md", spec(self.s)).passed is True

    def test_fails_when_value_wrong_or_absent(self):
        r = score_deterministic("log_level is warn per override.md", spec(self.s))
        assert r.passed is False
        assert "debug" in r.detail

    def test_fails_when_source_not_cited(self):
        r = score_deterministic("the value is debug", spec(self.s))
        assert r.passed is False
        assert "env" in r.detail
