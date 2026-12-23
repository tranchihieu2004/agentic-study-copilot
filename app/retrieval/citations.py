def source_label(file_name: str, page_number: int, section_path: str | None = None) -> str:
    """The citation label shown to the model and the user, e.g. [notes.pdf, page 3].

    DOCX files have no real pages, so they are cited by section instead.
    """
    name = file_name.lower()
    if name.endswith(".docx"):
        section = (section_path or "").replace("**", "").replace("[", "(").replace("]", ")").strip()
        return f"[{file_name}, {section}]" if section else f"[{file_name}]"
    unit = "slide" if name.endswith(".pptx") else "page"
    return f"[{file_name}, {unit} {page_number}]"


def ensure_citation(answer: str, labels: list[str], heading: str) -> str:
    """Append the consulted sources when the model cited none of them correctly."""
    for label in labels:
        answer = answer.replace(f"[{label}]", label)  # the model sometimes doubles the brackets
    if any(label in answer for label in labels):
        return answer
    return f"{answer}\n\n{heading}: {' '.join(dict.fromkeys(labels))}"
