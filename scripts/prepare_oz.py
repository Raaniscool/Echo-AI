"""Download and split The Wonderful Wizard of Oz by chapter."""
from __future__ import annotations

import argparse
import re
import urllib.request
from pathlib import Path

SOURCE_URL = "https://www.gutenberg.org/cache/epub/55/pg55.txt"
START_MARKER = "*** START OF THE PROJECT GUTENBERG EBOOK"
END_MARKER = "*** END OF THE PROJECT GUTENBERG EBOOK"
CHAPTER_PATTERN = re.compile(r"(?m)^CHAPTER\\s+[IVXLCDM]+\\.\\s*$")


def extract_chapters(text: str) -> list[str]:
    matches = list(CHAPTER_PATTERN.finditer(text))
    chapters: list[str] = []
    for index, match in enumerate(matches):
        stop = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        chapter = text[match.start():stop].strip()
        if chapter:
            chapters.append(chapter)
    return chapters


def prepare(output_dir: Path, validation_chapters: int = 5) -> tuple[Path, Path]:
    if validation_chapters < 1:
        raise ValueError("validation_chapters must be at least 1")
    request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "ECHO-AI-research/0.1"})
    with urllib.request.urlopen(request, timeout=30) as response:
        raw = response.read().decode("utf-8-sig")
    start = raw.find(START_MARKER)
    if start < 0:
        raise ValueError("Project Gutenberg start marker was not found")
    start = raw.find("\\n", start)
    end = raw.find(END_MARKER, start)
    if end < 0:
        raise ValueError("Project Gutenberg end marker was not found")
    body = raw[start:end].strip()
    chapters = extract_chapters(body)
    if len(chapters) != 24:
        raise ValueError(f"Expected 24 Oz chapters, found {len(chapters)}")
    if len(chapters) <= validation_chapters:
        raise ValueError("Not enough chapters for the requested held-out split")
    train_text = "\\n\\n".join(chapters[:-validation_chapters])
    validation_text = "\\n\\n".join(chapters[-validation_chapters:])
    if len(train_text.encode("utf-8")) < 65 or len(validation_text.encode("utf-8")) < 2:
        raise ValueError("Prepared corpus is unexpectedly small")
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path, validation_path = output_dir / "train.txt", output_dir / "validation.txt"
    train_path.write_text(train_text, encoding="utf-8")
    validation_path.write_text(validation_text, encoding="utf-8")
    (output_dir / "SOURCE.txt").write_text(
        "The Wonderful Wizard of Oz by L. Frank Baum, Project Gutenberg ebook #55.\\n"
        "Source: " + SOURCE_URL + "\\n"
        "Project Gutenberg identifies this ebook as public domain in the USA.\\n"
        "Split: first chapters for training; final " + str(validation_chapters) + " chapters held out for validation.\\n"
        "The text is downloaded at runtime and is not committed to this repository.\\n",
        encoding="utf-8",
    )
    return train_path, validation_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a public-domain fantasy novel split by chapter.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/oz"))
    parser.add_argument("--validation-chapters", type=int, default=5)
    args = parser.parse_args()
    train_path, validation_path = prepare(args.output_dir, args.validation_chapters)
    print(f"Training text: {train_path}")
    print(f"Validation text: {validation_path}")


if __name__ == "__main__":
    main()
