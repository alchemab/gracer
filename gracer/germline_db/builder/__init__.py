"""The `gracer db build` orchestration: pipeline runs the build, config
resolves and validates what to build, steps drives sources/ and alignments/
and builds the HMMs, lockfile records and checks the result, igblast builds
the optional BLAST databases."""
