"""Compile the university-aligned sessions into the GitHub Pages data file."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent.parent / "docs" / "data"
MARKERS = ("# ", "? ", "> ", "* ", "= ", "^ ")

def read_source(file, sources, sessions):
    current = None
    active = None
    for line_number, raw in enumerate(file.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if line.startswith("@ "):
            lesson_id, *keys = line[2:].split()
            if lesson_id in sessions or not keys or any(key not in sources for key in keys):
                raise ValueError(f"{file}:{line_number} · duplicate lesson or unknown sources")
            if not any(sources[key]["university"] for key in keys):
                raise ValueError(f"{file}:{line_number} · university reading required")
            current = {"sources": keys, "notes": [], "tasks": []}
            sessions[lesson_id] = current
            active = None
        elif line[:2] in MARKERS:
            marker, content = line[:2], line[2:]
            if current is None or not content:
                raise ValueError(f"{file}:{line_number} · missing lesson or content")
            if marker == "# ":
                current["notes"].append({"title": content, "body": ""})
                active = (current["notes"][-1], "body")
            elif marker == "* ":
                current["tasks"].append(content)
                active = None
            else:
                field = {"? ": "problem", "> ": "solution", "= ": "evidence", "^ ": "exit"}[marker]
                if field in current:
                    raise ValueError(f"{file}:{line_number} · duplicate {field}")
                current[field] = content
                active = (current, field)
        elif active:
            target, field = active
            target[field] += "\n" + line
        elif line:
            raise ValueError(f"{file}:{line_number} · unexpected text")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int, choices=range(1, 25), default=24, metavar="UNIT")
    args = parser.parse_args()
    sources = json.loads((ROOT / "sources.json").read_text(encoding="utf-8"))
    lessons = json.loads((DATA / "lessons.json").read_text(encoding="utf-8"))
    sessions = {}
    for file in sorted(ROOT.glob("unit*.txt")):
        read_source(file, sources, sessions)
    if set(sessions) - set(lessons):
        raise ValueError("Unknown lesson keys")
    required = [key for key in lessons if int(key.split(".")[0]) <= args.through]
    for key in required:
        session = sessions[key]
        if len(session["notes"]) < 2 or len(session["tasks"]) < 2:
            raise ValueError(f"{key} · missing explanations or lab tasks")
        for field in ("problem", "solution", "evidence", "exit"):
            if not session.get(field, "").strip():
                raise ValueError(f"{key} · missing {field}")
        for note in session["notes"]:
            note["body"] = note["body"].strip()
            if len(note["body"].split()) < 35:
                raise ValueError(f"{key} · expand {note['title']}")
        for field in ("problem", "solution", "evidence", "exit"):
            session[field] = session[field].strip()
    visible = {key: sessions[key] for key in required}
    used = {source for session in visible.values() for source in session["sources"]}
    course = {"sources": {key: value for key, value in sources.items() if key in used}, "sessions": visible}
    (DATA / "sessions.json").write_text(json.dumps(course, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"{len(visible)} ders oturumu, {len(used)} doğrulanmış okuma.")

if __name__ == "__main__":
    main()
