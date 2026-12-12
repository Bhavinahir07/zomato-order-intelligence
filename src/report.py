import os

REPORT = "reports/partA_data_audit.md"


def write_from_marker(marker, sections, path=REPORT):
    text = ""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            text = f.read()
    base = text.split(marker)[0].rstrip()
    start = base + "\n\n" if base else ""
    with open(path, "w", encoding="utf-8") as f:
        f.write(start + marker + "\n\n" + "\n\n".join(sections) + "\n")