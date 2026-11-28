from cmv.text import clean_body, clean_post_text, clean_title, count_words

FOOTER = "My view.\n\n_____\n> *Hello, users of CMV! This is a footnote from your moderators.*"


def test_footer_removed():
    assert clean_post_text("CMV: x", FOOTER) == "x\nMy view."


def test_older_footer_wording_removed():
    body = "My view.\n_____\n> *This is a footnote from the CMV moderators. We'd like to remind you"
    assert clean_body(body) == "My view."


def test_underscore_separator_inside_the_post_kept():
    assert clean_body("_____\n\nMy view.\n_____\nMore.") == "My view.\n\nMore."


def test_inline_edit_at_the_start_keeps_the_line():
    assert clean_body("(EDIT: My view has been changed) I believe this.") == "I believe this."


def test_edit_blocks_removed():
    assert clean_post_text("T", "Point one.\nEDIT: thanks for the delta, people") == "T\nPoint one."
    assert clean_post_text("T", "Point one.\nUpdate 2: wow") == "T\nPoint one."


def test_edit_at_the_top_keeps_the_post():
    body = "**[EDIT: View changed by /u/someone.]**\n\nMy real view.\nSecond line."
    assert clean_body(body) == "My real view.\nSecond line."


def test_inline_edit_note_removed():
    body = "A cheap desktop (edit: a regular HP) is enough.\nMore text."
    assert clean_body(body) == "A cheap desktop is enough.\nMore text."


def test_carriage_return_line_breaks():
    assert clean_body("Point one.\r\rEDIT: changed my mind") == "Point one."
    assert clean_body("Point one.\r\nEDIT: changed my mind") == "Point one."


def test_double_escaped_delta_removed():
    assert clean_body("I think &amp;#8710; is fair") == "I think is fair"


def test_delta_tokens_removed():
    assert clean_body("!Delta for you Δ and ∆") == "for you and"


def test_placeholder_bodies_give_title_only():
    for body in ["[deleted]", "[removed]", "", None]:
        assert clean_post_text("CMV: x", body) == "x"
    assert clean_post_text(None, None) == ""


def test_curly_quotes_straightened():
    assert clean_body("“fair” isn’t ‘odd’") == "\"fair\" isn't 'odd'"


def test_cmv_prefix_variants():
    for title in ["CMV: a b", "[CMV] a b", "cmv - a b", "CMV a b", "CMW: a b"]:
        assert clean_title(title) == "a b"
    assert clean_title("CMVs are fun") == "CMVs are fun"


def test_count_words():
    assert count_words("I don't know, 42") == 4
    assert count_words("") == 0
