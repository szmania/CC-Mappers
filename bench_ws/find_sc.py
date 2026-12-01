with open('.cecli.plans.md', encoding='utf-8') as f:
    lines = f.read().splitlines(keepends=True)
for i, ln in enumerate(lines):
    if ('0 diff on processed XML' in ln or '30%+ reduction in total run time' in ln
            or 'All unit and integration tests pass' in ln
            or 'Pool-cache hit counts increase vs baseline' in ln
            or 'Peak RSS within +10% of baseline' in ln):
        print(f'L{i+1}: {ln.rstrip()}')
