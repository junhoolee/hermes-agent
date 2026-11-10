"""Underscore emphasis in rich_text must follow CommonMark's intraword rule.

Emoji shortcodes and identifiers contain underscores; splitting them into
italic runs renders ``:white_check_mark:`` as ``:white`` + *check* + ``mark:``.
"""

from plugins.platforms.slack.block_kit import render_blocks


def _list_item_elements(markdown):
    blocks = render_blocks(markdown)
    assert blocks is not None
    return blocks[0]["elements"][0]["elements"][0]["elements"]


def _joined(elements):
    return "".join(e.get("text") or "" for e in elements)


def test_emoji_shortcodes_in_list_item_stay_intact():
    els = _list_item_elements(
        "- :hourglass_flowing_sand: **check** then :white_check_mark: done"
    )
    assert not any(e.get("style", {}).get("italic") for e in els)
    text = _joined(els)
    assert ":hourglass_flowing_sand:" in text
    assert ":white_check_mark:" in text
    assert {"type": "text", "text": "check", "style": {"bold": True}} in els


def test_identifiers_with_underscores_stay_plain():
    els = _list_item_elements("- run update_check_main with max_retry_count")
    assert not any(e.get("style") for e in els)
    assert _joined(els) == "run update_check_main with max_retry_count"


def test_word_boundary_underscore_emphasis_still_renders():
    els = _list_item_elements("- a _real italic_ and __real bold__ here")
    assert {"type": "text", "text": "real italic", "style": {"italic": True}} in els
    assert {"type": "text", "text": "real bold", "style": {"bold": True}} in els


def test_emoji_shortcode_in_table_cell_stays_intact():
    blocks = render_blocks("| status | job |\n| --- | --- |\n| :white_check_mark: | ok |")
    assert blocks is not None and blocks[0]["type"] == "table"
    cell = blocks[0]["rows"][1][0]["elements"][0]["elements"]
    assert not any(e.get("style") for e in cell)
    assert _joined(cell) == ":white_check_mark:"
