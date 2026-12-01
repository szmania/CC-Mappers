with open('.cecli.plans.md', encoding='utf-8') as f:
    lines = f.read().splitlines(keepends=True)
for i in range(146, 158):
    print(f'L{i+1}: ' + repr(lines[i][:100]))
print('TOTAL', len(lines))
