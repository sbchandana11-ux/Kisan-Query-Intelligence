src = open("src/ui/theme.py").read()
lines = src.splitlines()
for i in range(78, 92):
    print(i+1, repr(lines[i]))
PY