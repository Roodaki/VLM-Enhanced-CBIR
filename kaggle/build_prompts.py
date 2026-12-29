"""Write the round-two prompts. Each variant changes exactly one clause of `retrieval`.

    python kaggle/build_prompts.py
"""

import os

OUT = os.path.join(os.path.dirname(__file__), "..", "prompts", "candidates_round2")

GOAL = (
    "Your description will be used for content-based image retrieval: given a query image, the system must find "
    "other images of the same category. Images of the same category should therefore get similar descriptions, and "
    "images of different categories clearly different ones.\n\n"
)
HIERARCHY = (
    "The main subject, or the scene if no single subject stands out, named from specific to general and separated "
    "by commas: its specific name if you are sure of it, its everyday name, and the broader category it belongs to."
)
NO_HIERARCHY = (
    "The main subject, or the scene if no single subject stands out. Give its specific name if you are sure of it."
)
VOCABULARY = "Use the most common word for each thing. "
APPEARANCE = " Then add the main colours, the materials and the viewpoint."
KNOWLEDGE = (
    " Then add general knowledge about this kind of subject that the picture does not show: what it is used for or "
    "how it lives, and where it is usually found."
)


def prompt(goal=GOAL, name=HIERARCHY, vocabulary=VOCABULARY, extra=""):
    visible = "Report only what is visible"
    if extra == KNOWLEDGE:
        visible += ", apart from that general knowledge"
    return (
        f"{goal}Describe the image. Return one JSON object with two string fields and nothing else.\n\n"
        f'"primary": at most 12 words. {name}\n\n'
        '"extended": at most 35 words, comma-separated phrases in normal English word order, most distinctive first. '
        "Cover, where visible: the parts that identify the subject, what is happening, the place or setting, and "
        f"other objects that belong with it.{extra}\n\n"
        f"{vocabulary}{visible}. Do not name people. Do not guess: if you are unsure of a specific name, use the "
        'general one. Do not repeat phrases from "primary" in "extended".\n'
    )


PROMPTS = {
    "retrieval": prompt(),
    "retrieval_no_goal": prompt(goal=""),
    "retrieval_no_hierarchy": prompt(name=NO_HIERARCHY),
    "retrieval_no_vocabulary": prompt(vocabulary=""),
    "retrieval_plus_appearance": prompt(extra=APPEARANCE),
    "retrieval_plus_knowledge": prompt(extra=KNOWLEDGE),
    # control: is a description better than a bare category name?
    "label": "Name the category of the main subject of this image in one to three words. Return only the name.\n",
}

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, text in PROMPTS.items():
        with open(os.path.join(OUT, f"{name}.md"), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print(f"{name}: {len(text.split())} words")
