with open('mapper_tools/culture_fixer.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()
    for i, line in enumerate(lines, 1):
        if 'log' in line.lower() or 'setup' in line.lower() or 'log_dir' in line.lower():
            print(f'{i}: {lines[i-1].rstrip()}')