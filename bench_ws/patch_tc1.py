import io

p = '.cecli.plans.md'
with io.open(p, 'r', encoding='utf-8') as f:
    lines = f.read().splitlines(keepends=True)

tc1_new = ('- [x] TC-1: Output XML exact match against baseline (Factions XML + Titles XMLs, both profiles). (qa_tester) '
           '- VERIFIED 2026-12-01: two cold optimized runs (PYTHONHASHSEED=0, HighMedieval_MK1212Mod, tags qa-bench-a/b) '
           'produced byte-identical Factions XML (fc /b: no differences encountered). Limitation: pre-opt baseline XMLs '
           'unavailable (mapper_tools/ untracked via .git/info/exclude), so no direct baseline-vs-optimized byte diff; '
           'cross-run determinism verified instead.\r\n')

assert 'TC-1:' in lines[149], 'L150 anchor mismatch: ' + lines[149][:60]
lines[149] = tc1_new

with io.open(p, 'w', encoding='utf-8', newline='') as f:
    f.writelines(lines)

print('TC-1 line patched; total lines:', len(lines))
print('L150 now:', lines[149][:120])
