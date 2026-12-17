import re
from pathlib import Path
from langchain_core.documents import Document

SOURCES = {
    "confluence": ["all_employees"],
    "google_drive": ["all_employees"],
    "github": ["engineering", "product", "exec"],
    "linear": ["engineering", "product", "exec"],
    "jira": ["support", "engineering", "exec"],
    "hubspot": ["sales", "exec"],
    "fireflies": ["sales", "product", "exec"],
    "gmail": ["exec"],
    "slack": ["all_employees"],
}

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")

def _get_source(file_path: Path) -> str:
    for part in reversed(file_path.parts[:-1]):
        if part.lower() in SOURCES:
            return part.lower()
    return file_path.parent.name.lower()


def _slack_roles(channel: str) -> list[str]:
    ch = channel.lower().lstrip("#")
    if ch.startswith(("eng", "sec")) or ch in {"architecture", "devex", "incidents"}:
        return ["engineering", "exec"]
    if ch in {"sales", "marketing", "partnerships"}:
        return ["sales", "exec"]
    if ch in {"support", "customer-success"}:
        return ["support", "engineering", "exec"]
    if ch == "product":
        return ["product", "engineering", "exec"]
    return ["all_employees"]


def load_documents(folder_path, limit=None, limit_per_source=None):
    documents = []
    source_counts = {}

    for file_path in Path(folder_path).rglob("*.txt"):
        if limit and len(documents) >= limit:
            break

        source = _get_source(file_path)
        if limit_per_source and source_counts.get(source, 0) >= limit_per_source:
            continue

        content = file_path.read_text(encoding="utf-8", errors="replace").strip()
        if not content:
            continue

        source_counts[source] = source_counts.get(source, 0) + 1
        metadata = {
            "doc_id": file_path.stem.split("__")[0],
            "source": source,
            "file_name": file_path.name,
            "allowed_roles": list(SOURCES.get(source, ["all_employees"])),
            "allowed_users": [],
        }

        if source == "gmail":
            header_lines = [l for l in content.splitlines() if l.startswith(("From:", "To:", "Cc:"))]
            metadata["allowed_users"] = sorted({e.lower() for l in header_lines for e in EMAIL_RE.findall(l)})
        elif source == "slack":
            first_line = content.splitlines()[0].strip()
            if re.fullmatch(r"#?[a-z][a-z0-9_-]{1,40}", first_line):
                metadata["channel"] = first_line.lstrip("#")
                metadata["allowed_roles"] = _slack_roles(metadata["channel"])

        documents.append(Document(page_content=content, metadata=metadata))

    return documents


load_markdown_folder = load_documents
