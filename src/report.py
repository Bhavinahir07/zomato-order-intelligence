REPORT = "reports/partA_data_audit.md"


def write_from_marker(marker, sections, path=REPORT):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    base = text.split(marker)[0]
    with open(path, "w", encoding="utf-8") as f:
        f.write(base.rstrip() + "\n\n" + marker + "\n\n" + "\n\n".join(sections) + "\n")