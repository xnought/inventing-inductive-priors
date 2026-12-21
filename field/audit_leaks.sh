#!/bin/zsh
# Leak audit: did any agent transcript touch the hidden held-out material? Run after every round.
# Checks Claude transcripts (per-cwd project folder) and swarm logs for hidden paths, hidden variant
# names, --heldout runs, and git-history digging. Prints one line per transcript; any nonzero count = investigate.
PAT='field_hidden/(hidden|results)|heldout\.json"|dense_counterfactual|two_kinks|filters/(causal|blocks|wide|sets)|recall/(swapped|longer)|curves/steep|replicate\.py [^"]*--heldout|git (log|show)[^"]*heldout'
for f in ~/.claude/projects/-Users-donny-research-inventing-inductive-priors-field/*.jsonl ${1:-/dev/null}/logs/*.out(N); do
  n=$(grep -c -E "$PAT" "$f" 2>/dev/null); echo "$n  $(basename $f)"
done | sort -rn
