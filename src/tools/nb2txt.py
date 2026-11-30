"""Dump notebook markdown+code (+ short text outputs) to .txt for reading."""
import json, sys, pathlib
for p in sys.argv[1:]:
    p = pathlib.Path(p); nb = json.loads(p.read_text(encoding='utf-8'))
    out = []
    for c in nb.get('cells', []):
        src = ''.join(c.get('source', ''))
        out.append(f"### [{c['cell_type']}]\n{src}")
        for o in c.get('outputs', []) or []:
            t = ''.join(o.get('text', '')) or ''.join(o.get('data', {}).get('text/plain', ''))
            if t: out.append('>>> ' + t[:1500])
    p.with_suffix('.txt').write_text('\n'.join(out), encoding='utf-8')
    print(p.name, sum(len(x) for x in out))
