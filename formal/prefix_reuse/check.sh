#!/usr/bin/env bash
# Clean build (library + checker) with wall time, axiom audit of every theorem, sorry / native_decide / axiom
# scan, line counts, and the checker demo on the fixtures. Usage: ./check.sh [--regen]  (--regen reruns gen.py)
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.elan/bin:$PATH"
lean --version

[[ "${1:-}" == "--regen" ]] && python3 fixtures/gen.py

rm -rf .lake/build
start=$(python3 -c 'import time; print(time.time())')
lake build 2>&1 | grep -v '^trace' | tail -3
end=$(python3 -c 'import time; print(time.time())')
python3 -c "print(f'clean lake build: {$end - $start:.1f} s')"

echo "# axioms used by every theorem (expect only propext / Quot.sound / Classical.choice)"
{
  echo "import PrefixReuse"
  echo "open PrefixReuse"
  rg -o --no-filename '^theorem [^ ]+' PrefixReuse | awk '{print "#print axioms " $2}'
} > .lake/Axioms.lean
lake env lean .lake/Axioms.lean > .lake/axioms.log 2>&1
echo "theorems: $(grep -c '^#print' .lake/Axioms.lean)"
sed -E 's/.* depends on axioms: //; s/.*does not depend on any axioms.*/(none)/' .lake/axioms.log | sort | uniq -c
if grep -Eq 'sorryAx|error' .lake/axioms.log; then echo "AXIOM AUDIT FAILED"; cat .lake/axioms.log; exit 1; fi

echo "# sorry / admit / native_decide / axiom declarations (expect none)"
rg -n -w 'sorry|native_decide' PrefixReuse PrefixReuse.lean Main.lean || echo "none"
rg -n '^\s*(axiom|admit|opaque)\b|@\[(extern|implemented_by)' PrefixReuse PrefixReuse.lean Main.lean || echo "none"

echo "# lines per file (total / code without comments and blank lines / theorems)"
for f in PrefixReuse/*.lean Main.lean; do
  code=$(python3 - "$f" <<'EOF'
import re, sys
src = re.sub(r'/-.*?-/', '', open(sys.argv[1]).read(), flags=re.S)
print(sum(1 for l in src.splitlines() if l.strip() and not l.strip().startswith('--')))
EOF
)
  echo "$f: total=$(wc -l < "$f" | tr -d ' ') code=$code theorems=$(rg -c '^theorem ' "$f" || echo 0)"
done

echo "# checker demo (exit 0 = every verdict as its _expect)"
for f in fixtures/small_pass.jsonl fixtures/small_fail.jsonl fixtures/gen_b256.jsonl fixtures/gen_b256_mutants.jsonl; do
  ./.lake/build/bin/prefixcheck "$f" | tail -1
done
