from scripts.prepare_oz import extract_chapters


def test_extracts_chapters_in_order():
    text = """CHAPTER I.
First chapter text.

CHAPTER II.
Second chapter text.

CHAPTER III.
Third chapter text."""
    chapters = extract_chapters(text)
    assert len(chapters) == 3
    assert chapters[0].startswith("CHAPTER I.")
    assert "Second chapter text." in chapters[1]
    assert chapters[2].endswith("Third chapter text.")


def test_ignores_non_chapter_text():
    text = """A title and introduction.

CHAPTER I.
Only chapter."""
    assert extract_chapters(text) == ["CHAPTER I.\nOnly chapter."]
