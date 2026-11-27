"""AIRR locus names and the chain-type codes gracer uses internally.

Leaf module: imports nothing from gracer, so every layer (numbering,
annotation, build_database, cli) can depend on it. The mapping used to be
declared separately in four of them.

gracer identifies a chain by a single letter internally (``H``, ``K``, ``L``
for immunoglobulin; ``A``, ``B``, ``G``, ``D`` for T-cell receptor) because
that is how the HMM and profile names are suffixed. AIRR output and the CLI
speak in locus names (``IGH``, ``TRB``, …).
"""

from __future__ import annotations

CHAIN_TYPE_TO_LOCUS: dict[str, str] = {
    "H": "IGH",
    "K": "IGK",
    "L": "IGL",
    "A": "TRA",
    "B": "TRB",
    "G": "TRG",
    "D": "TRD",
}

LOCUS_TO_CHAIN: dict[str, str] = {locus: chain for chain, locus in CHAIN_TYPE_TO_LOCUS.items()}

#: Chain types carried by immunoglobulin loci. The Chothia, Kabat and Martin
#: scheme definitions only cover these; IMGT and AHo additionally handle TCR.
IG_CHAINS: frozenset[str] = frozenset({"H", "K", "L"})

#: Chain types carried by T-cell receptor loci.
TCR_CHAINS: frozenset[str] = frozenset({"A", "B", "G", "D"})

#: Every chain type gracer can number.
ALL_CHAINS: frozenset[str] = IG_CHAINS | TCR_CHAINS

#: Every AIRR locus gracer knows, in display order (IG first, then TCR).
ALL_LOCI: tuple[str, ...] = tuple(CHAIN_TYPE_TO_LOCUS.values())

#: The immunoglobulin loci.
IG_LOCI: frozenset[str] = frozenset(CHAIN_TYPE_TO_LOCUS[c] for c in IG_CHAINS)

#: The cartilaginous-fish taxa of the IMGT/V-QUEST reference (sharks, skates,
#: a ratfish), heavy chain only. The build leaves their germline gapping alone,
#: Phase 2 skips germline layout and CDR3-tail recovery for them, and the
#: pre-classifier gives them a tighter species margin.
CHONDRICHTHYES_LABELS: frozenset[str] = frozenset(
    {
        "Ginglymostoma cirratum",
        "Carcharhinus leucas",
        "Carcharhinus plumbeus",
        "Heterodontus francisci",
        "Hydrolagus colliei",
        "Leucoraja erinacea",
        "Orectolobus maculatus",
        "Raja eglanteria",
    }
)

#: The taxa among them whose IGH germlines are VNAR domains (48 of nurse
#: shark's 51 V alleles, all 7 of wobbegong's). VNAR has no CDR2, so the runner
#: numbers these in IMGT only. The other taxa carry conventional heavy-chain V
#: genes with a CDR2 and number under every scheme.
VNAR_SPECIES_LABELS: frozenset[str] = frozenset({"Ginglymostoma cirratum", "Orectolobus maculatus"})
