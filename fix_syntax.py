"""Fix syntax error in comprehensive_evaluation.py"""
with open('comprehensive_evaluation.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Find and fix the issue around line 332
for i, line in enumerate(lines):
    if i == 331:  # Line 332 (0-indexed)
        # Check if this is the problematic pbar.close()
        if 'pbar.close()' in line and i + 1 < len(lines) and 'except' in lines[i + 1]:
            # Remove this line - it's in the wrong place
            lines[i] = ''
            break

# Write back
with open('comprehensive_evaluation.py', 'w', encoding='utf-8') as f:
    f.writelines(lines)

print("Fixed syntax error")
