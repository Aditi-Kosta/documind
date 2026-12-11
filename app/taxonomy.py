"""Closed vocabularies for document types and the vault folder layout.

Both the LLM schema and the filesystem layout are driven from here so the model
can never invent a folder that does not exist.
"""

from __future__ import annotations

DOC_TYPES: tuple[str, ...] = (
    "certificate",
    "offer_letter",
    "resume",
    "academic_record",
    "assignment",
    "presentation",
    "research_paper",
    "project_documentation",
    "notes",
    "invoice",
    "id_document",
    "code",
    "config",
    "other",
)

DOC_TYPE_LABELS: dict[str, str] = {
    "certificate": "Certificate",
    "offer_letter": "Offer Letter",
    "resume": "Resume",
    "academic_record": "Academic Record",
    "assignment": "Assignment",
    "presentation": "Presentation",
    "research_paper": "Research Paper",
    "project_documentation": "Project Documentation",
    "notes": "Notes",
    "invoice": "Invoice",
    "id_document": "ID Document",
    "code": "Code",
    "config": "Config",
    "other": "Document",
}

# root -> allowed subfolders. The first entry is the fallback for that root.
CATEGORIES: dict[str, tuple[str, ...]] = {
    "Certificates": ("Programming", "AI_ML", "Cloud_Data", "Design", "Other"),
    "Academics": ("Assignments", "Labs", "Notes", "Exams", "Other"),
    "Projects": ("Documentation", "Code", "Other"),
    "Research": ("Papers", "References", "Other"),
    "Work": ("Internships", "Offers", "Reviews", "Other"),
    "Personal": ("Other",),
    "Other": ("Other",),
}

CATEGORY_ROOTS: tuple[str, ...] = tuple(CATEGORIES.keys())
FALLBACK_ROOT = "Other"
FALLBACK_SUB = "Other"


def resolve_category(root: str | None, sub: str | None) -> tuple[str, str]:
    """Map possibly-invalid AI output onto a real folder path."""

    root = (root or "").strip()
    sub = (sub or "").strip()

    if root not in CATEGORIES:
        # Accept a subfolder name as the root, e.g. model said "Programming".
        for candidate, subs in CATEGORIES.items():
            if root.lower() == candidate.lower():
                root = candidate
                break
            for item in subs:
                if root.lower() == item.lower():
                    root, sub = candidate, item
                    break
        else:
            return FALLBACK_ROOT, FALLBACK_SUB

    allowed = CATEGORIES[root]
    if sub not in allowed:
        for item in allowed:
            if sub.lower() == item.lower():
                sub = item
                break
        else:
            sub = allowed[-1] if allowed[-1] == "Other" else allowed[0]

    return root, sub
