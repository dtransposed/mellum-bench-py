from mellum_bench.harnesses.extract import extract_text


class TestExtractText:
    def test_plain_text_passthrough(self):
        assert extract_text("just text") == "just text"

    def test_whole_output_json_result_field(self):
        assert extract_text('{"result": "the answer"}') == "the answer"

    def test_pi_style_nested_message(self):
        assert extract_text('{"message": {"content": "hi"}}') == "hi"

    def test_jsonl_event_stream_collects_text_parts(self):
        # opencode-style: {part:{type:"text",text}} events, one per line.
        stream = (
            '{"part": {"type": "text", "text": "Hello "}}\n'
            '{"part": {"type": "text", "text": "world"}}\n'
        )
        assert extract_text(stream) == "Hello world"

    def test_messages_array_takes_last_assistant_content(self):
        out = '{"messages": [{"content": "first"}, {"content": "last"}]}'
        assert extract_text(out) == "last"

    def test_empty_returns_empty(self):
        assert extract_text("   ") == ""
