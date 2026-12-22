import re
from pathlib import Path
from langchain_core.documents import Document

SOURCES = {
    "confluence": ["all_employees"],
    "google_drive": ["all_employees"],
    "github": ["engineering", "product", "exec"],
    "jira": ["support", "engineering", "exec"],
    "hubspot": ["sales", "exec"],
    "fireflies": ["sales", "product", "exec"],
    "gmail": ["exec"],
    "slack": ["all_employees"],
}
# Example: SOURCES["jira"] -> ["support", "engineering", "exec"]

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
# Example: EMAIL_RE.findall("From: Vivek <vivek.kulkarni@redwood.ai>, CEO <ceo@redwood.ai>")
#       -> ["vivek.kulkarni@redwood.ai", "ceo@redwood.ai"]


def _get_source(file_path: Path) -> str:
    """Find which connector (e.g. 'jira', 'gmail') a file belongs to from its folder path."""
    # Example input: file_path = Path("data/raw/jira_slice_0001/jira/dsid_123__bug.txt")

    all_parts = file_path.parts
    # Example output: ("data", "raw", "jira_slice_0001", "jira", "dsid_123__bug.txt")

    folder_names = all_parts[:-1]
    # Example output: ("data", "raw", "jira_slice_0001", "jira")  # drops the filename

    for folder in reversed(folder_names):
        # Checks from right to left: "jira" -> "jira_slice_0001" -> "raw" -> "data"
        folder_lower = folder.lower()
        # Example output: "jira"

        if folder_lower in SOURCES:
            return folder_lower
            # Example output: "jira" (stops immediately on first match)

    immediate_folder = file_path.parent.name
    # Example (if input was Path("data/raw/notion/notes.txt")): "notion"
    return immediate_folder.lower()
    # Example output: "notion"


def _slack_roles(channel: str) -> list[str]:
    ch = channel.lower().lstrip("#")
    # Example: "#Eng-Infra" -> "eng-infra"

    if ch.startswith(("eng", "sec")) or ch in {"architecture", "devex", "incidents"}:
        return ["engineering", "exec"]
        # Example: "eng-ml" or "incidents" -> ["engineering", "exec"]

    if ch in {"sales", "marketing", "partnerships"}:
        return ["sales", "exec"]
        # Example: "sales" -> ["sales", "exec"]

    if ch in {"support", "customer-success"}:
        return ["support", "engineering", "exec"]
        # Example: "support" -> ["support", "engineering", "exec"]

    if ch == "product":
        return ["product", "engineering", "exec"]
        # Example: "product" -> ["product", "engineering", "exec"]

    return ["all_employees"]
    # Example: "general" -> ["all_employees"]


def load_documents(folder_path):
    # Example call: load_documents("data/sample")
    documents = []

    for file_path in Path(folder_path).rglob("*.txt"):
        # Finds every .txt file recursively inside folder_path.
        # Example file_path: Path("data/sample/gmail/dsid_00002568__20260625-payment.txt")

        source = _get_source(file_path)
        # Example output: "gmail"


        content = file_path.read_text(encoding="utf-8", errors="replace").strip()
        # Example output: "From: Vivek <vivek.kulkarni@redwood.ai>\nTo: ...\n\nBody text..."

        if not content:
            continue
            # Skips empty / whitespace-only files

        metadata = {
            "doc_id": file_path.stem.split("__")[0],
            # Example: "dsid_00002568__20260625-payment" -> "dsid_00002568"
            "source": source,
            # Example: "gmail"
            "file_name": file_path.name,
            # Example: "dsid_00002568__20260625-payment.txt"
            "allowed_roles": list(SOURCES.get(source, ["all_employees"])),
            # Example: ["exec"] (copied via list(...) so editing it doesn't mutate SOURCES)
            "allowed_users": [],
            # Example: [] (populated below for gmail files)
        }

        if source == "gmail":
            header_lines = [l for l in content.splitlines() if l.startswith(("From:", "To:", "Cc:"))]
            # Example output:
            # ["From: Vivek <vivek.kulkarni@redwood.ai>", "To: CEO <ceo@redwood.ai>"]
            headers=[]
            for mails in header_lines:
                header=EMAIL_RE.findall(mails.lower())
                headers.extend(header)
            metadata["allowed_users"]=sorted(set(headers))  

            # Example output: ["ceo@redwood.ai", "vivek.kulkarni@redwood.ai"]

        elif source == "slack":
            first_line = content.splitlines()[0].strip()
            # Example output: "eng-ml" (or "#sales", or "1795012345")

            if re.fullmatch(r"#?[a-z][a-z0-9_-]{1,40}", first_line):
                # Checks if first_line looks like a valid channel name (starts with a-z).
                # Example: "eng-ml" -> matches | "1795012345" -> does NOT match (keeps ["all_employees"])
            
                metadata["allowed_roles"] = _slack_roles(first_line)
                # Example output: ["engineering", "exec"]

        documents.append(Document(page_content=content, metadata=metadata))
        # Example appended item:
        # Document(
        #     page_content="From: Vivek <vivek.kulkarni@redwood.ai>...",
        #     metadata={
        #         "doc_id": "dsid_00002568",
        #         "source": "gmail",
        #         "file_name": "dsid_00002568__20260625-payment.txt",
        #         "allowed_roles": ["exec"],
        #         "allowed_users": ["ceo@redwood.ai", "vivek.kulkarni@redwood.ai"],
        #     },
        # )

    return documents
    # Example output: list of 80 LangChain Document objects (when run on data/sample)
