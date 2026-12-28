def build_story_prompt(
    idea,
    genre="",
    tone="",
    setting="",
    characters="",
    conflict="",
    style_notes="",
    constraints="",
):
    """Turn writer-provided fields into a reviewable generation prompt."""
    sections = [
        "Write an original story using the writer's direction below.",
        f"Story idea: {idea.strip()}",
    ]

    optional_sections = [
        ("Genre", genre),
        ("Tone", tone),
        ("Setting", setting),
        ("Characters", characters),
        ("Central conflict", conflict),
        ("Style notes", style_notes),
        ("Constraints", constraints),
    ]
    sections.extend(
        f"{label}: {value.strip()}"
        for label, value in optional_sections
        if value and value.strip()
    )
    sections.append(
        "Begin with the story itself. Do not restate these instructions or add commentary."
    )
    return "\n\n".join(sections)
