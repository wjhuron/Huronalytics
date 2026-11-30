"""Run cards/pitcher.py or cards/hitter.py with settings-block overrides, without
editing the file. The settings blocks are per-run scratch that Wally edits by hand,
and some options there (social, milb_corpus) can only be turned ON from the CLI, so
a batch run that needs them OFF patches the in-memory source instead.

    python3 scripts/research/milb_fa/run_card.py pitcher '{"milb_corpus": false}' --pitchers "Last, First"

Each override replaces the right-hand side of one `    key = value` line inside
main()'s settings block; a key that matches no line is an error, not a no-op.
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main():
    side, overrides = sys.argv[1], json.loads(sys.argv[2])
    path = os.path.join(ROOT, 'cards', f'{side}.py')
    src = open(path).read()
    head, sep, body = src.partition('\ndef main():\n')
    if not sep:
        sys.exit(f'{path}: no main() found')
    block_end = body.index('argparse.ArgumentParser')
    block, rest = body[:block_end], body[block_end:]
    for key, val in overrides.items():
        pat = re.compile(rf'^(    {re.escape(key)}\s*=\s*)([^#\n]*?)(\s*#.*)?$', re.M)
        block, n = pat.subn(lambda m: m.group(1) + repr(val) + (m.group(3) or ''), block, count=1)
        if n != 1:
            sys.exit(f'{side}.py settings block has no line for {key!r}; nothing rendered.')
    code = compile(head + sep + block + rest, path, 'exec')
    sys.argv = [path] + sys.argv[3:]
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.dirname(path))
    exec(code, {'__name__': '__main__', '__file__': path})


if __name__ == '__main__':
    main()
