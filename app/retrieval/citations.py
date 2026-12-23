def source_label(file_name: str, page_number: int) -> str:
    """The citation label shown to the model and the user, e.g. [notes.pdf, page 3]."""
    unit = "slide" if file_name.lower().endswith(".pptx") else "page"
    return f"[{file_name}, {unit} {page_number}]"


def ensure_citation(answer: str, labels: list[str], heading: str) -> str:
    """Append the consulted sources when the model cited none of them correctly."""
    if any(label in answer for label in labels):
        return answer
    return f"{answer}\n\n{heading}: {' '.join(dict.fromkeys(labels))}"
