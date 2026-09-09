import re

# A species key becomes a path component (``{key}_{chain}{gene}.fasta``), so it
# has to stay a single, ordinary filename. Real species labels are binomial
# names — no separator has ever appeared in one — so anything outside this set
# is corruption or a crafted header rather than a name worth preserving.
_SAFE_SPECIES_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


def label_to_key(label: str) -> str:
    """Convert a species label to its underscore key form: 'Homo sapiens' → 'Homo_sapiens'."""
    return label.replace(" ", "_")


def key_to_label(key: str) -> str:
    """Convert an underscore species key back to a label: 'Homo_sapiens' → 'Homo sapiens'."""
    return key.replace("_", " ")


def is_safe_species_key(key: str) -> bool:
    """True if *key* is usable as a single filename component.

    Rejects path separators, ``..``, absolute paths, leading dots, null bytes
    and other control characters. Deliberately a reject rather than a sanitise:
    rewriting a bad label would invent a species name the user never supplied
    and then carry it into their AIRR output.
    """
    if not key or len(key) > 128:
        return False
    return bool(_SAFE_SPECIES_KEY.fullmatch(key))
