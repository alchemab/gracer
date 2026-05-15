

def label_to_key(label: str) -> str:
    """Convert a species label to its underscore key form: 'Homo sapiens' → 'Homo_sapiens'."""
    return label.replace(" ", "_")


def key_to_label(key: str) -> str:
    """Convert an underscore species key back to a label: 'Homo_sapiens' → 'Homo sapiens'."""
    return key.replace("_", " ")
