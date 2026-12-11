"""Phase 0/1 integrity and provenance check (read-only on all inputs).

Compares local SHA-256 against the checksums computed on delta (server_checksums/*.txt,
fetched 2026-12-11) for: code under models/ and tests/, input data, campaign archive parts,
every extracted file of outputs/stage1/server_audit, and each run's protocol hashes.
Also checks that each local code file equals the git HEAD blob (git hash-object, which
applies core.autocrlf, so CRLF/LF-only differences count as equal).

Run from the repository root:
    python audit_stage1_verified/scripts/integrity_check.py <path-to-git.exe>
Writes audit_stage1_verified/INTEGRITY_REPORT.json and prints a summary.
"""
import hashlib, json, pathlib, subprocess, sys, platform, datetime

REPO = pathlib.Path.cwd()
V = REPO / 'audit_stage1_verified'
SC = V / 'server_checksums'
GIT = sys.argv[1] if len(sys.argv) > 1 else 'git'


def sha256(p, buf=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while b := f.read(buf):
            h.update(b)
    return h.hexdigest()


def read_sums(name):
    out = {}
    for line in (SC / name).read_text().splitlines():
        h, p = line.split(None, 1)
        out[p.strip()] = h
    return out


def compare(server, local_root, label):
    rows, counts = [], {'match': 0, 'mismatch': 0, 'missing_local': 0}
    for rel, h in sorted(server.items()):
        p = local_root / rel
        if not p.exists():
            rows.append({'file': rel, 'server_sha256': h, 'status': 'missing_local'}); counts['missing_local'] += 1; continue
        lh = sha256(p)
        st = 'match' if lh == h else 'mismatch'
        counts[st] += 1
        rows.append({'file': rel, 'bytes': p.stat().st_size, 'server_sha256': h, 'local_sha256': lh, 'status': st})
    print(f'{label}: {counts}')
    return {'counts': counts, 'files': rows}


report = {'generated': datetime.datetime.now().isoformat(timespec='seconds'),
          'python': platform.python_version(), 'repo': str(REPO),
          'note': 'server = SHA-256 computed on delta 2026-12-11 (server_checksums/). '
                  'local = this PC. match means byte-identical to the delta file at that time.'}

# 1. code: delta vs local working tree, and local vs git HEAD
code = compare(read_sums('code_sha256.txt'), REPO, 'code delta vs local')
head = subprocess.run([GIT, 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=REPO).stdout.strip()
for r in code['files']:
    p = REPO / r['file']
    if p.exists():
        blob = subprocess.run([GIT, 'hash-object', str(p)], capture_output=True, text=True, cwd=REPO).stdout.strip()
        headblob = subprocess.run([GIT, 'rev-parse', f'HEAD:{r["file"]}'], capture_output=True, text=True, cwd=REPO).stdout.strip()
        r['git_blob_local'] = blob; r['git_blob_HEAD'] = headblob; r['equals_HEAD'] = blob == headblob
code['git_HEAD'] = head
code['all_equal_HEAD'] = all(r.get('equals_HEAD') for r in code['files'])
print('code equals git HEAD', head[:8], ':', code['all_equal_HEAD'])
report['code'] = code

# 2. data
report['data'] = compare(read_sums('data_sha256.txt'), REPO, 'data delta vs local')

# 3. archive parts (local copies: export/ for split parts, repo root for the single zip)
arch = read_sums('archive_sha256.txt')
loc = {}
for rel in arch:
    name = pathlib.Path(rel).name
    cand = [REPO / 'export' / name, REPO / name]
    loc[rel] = next((c for c in cand if c.exists()), None)
rows, counts = [], {'match': 0, 'mismatch': 0, 'missing_local': 0}
for rel, h in sorted(arch.items()):
    p = loc[rel]
    if p is None:
        rows.append({'file': rel, 'server_sha256': h, 'status': 'missing_local'}); counts['missing_local'] += 1; continue
    lh = sha256(p); st = 'match' if lh == h else 'mismatch'; counts[st] += 1
    rows.append({'file': rel, 'local_path': str(p), 'bytes': p.stat().st_size, 'server_sha256': h, 'local_sha256': lh, 'status': st})
print('archive delta vs local:', counts)
report['archive'] = {'counts': counts, 'files': rows}

# 4. extracted server_audit files
sa = read_sums('server_audit_sha256.txt')
ex = compare(sa, REPO / 'outputs' / 'stage1', 'server_audit delta vs local')
local_files = {str(p.relative_to(REPO / 'outputs' / 'stage1')).replace('\\', '/')
               for p in (REPO / 'outputs/stage1/server_audit').rglob('*') if p.is_file()}
ex['extra_local_files'] = sorted(local_files - set(sa))
print('extra local files not on delta:', len(ex['extra_local_files']))
report['server_audit'] = {k: v for k, v in ex.items() if k != 'files'}
report['server_audit']['nonmatching'] = [r for r in ex['files'] if r['status'] != 'match']
(V / 'server_audit_sha256_local_vs_server.json').write_text(json.dumps(ex['files'], indent=1))

# 5. protocol hashes vs delta checkpoint/data checksums
ck = {pathlib.PurePosixPath(k).as_posix(): v for k, v in read_sums('ckpt_sha256.txt').items()}
data = read_sums('data_sha256.txt')
prot = []
for d in sorted((REPO / 'outputs/stage1/server_audit').iterdir()):
    pj = d / 'protocol.json'
    if not pj.exists():
        continue
    p = json.loads(pj.read_text())
    o = p['options']
    prot.append({'run': d.name, 'checkpoint': o['checkpoint'],
                 'checkpoint_sha256_matches_delta': ck.get(o['checkpoint']) == p['checkpoint_sha256'],
                 'paths_sha256_matches_delta': data.get(o['paths']) == p['paths_sha256'],
                 'split_sha256_matches_delta': data.get(o['split']) == p['split_sha256']})
for sub in ('thread_bench', 'thread_bench_path'):
    for d in sorted((REPO / 'outputs/stage1/server_audit' / sub).glob('t??')):
        p = json.loads((d / 'protocol.json').read_text()); o = p['options']
        prot.append({'run': f'{sub}/{d.name}', 'checkpoint': o['checkpoint'],
                     'checkpoint_sha256_matches_delta': ck.get(o['checkpoint']) == p['checkpoint_sha256'],
                     'paths_sha256_matches_delta': data.get(o['paths']) == p['paths_sha256'],
                     'split_sha256_matches_delta': data.get(o['split']) == p['split_sha256']})
bad = [r for r in prot if not all(r[k] for k in r if k.endswith('_delta'))]
print(f'protocols checked {len(prot)}, hash mismatches {len(bad)}')
report['protocol_hashes'] = {'checked': len(prot), 'mismatches': bad}

(V / 'INTEGRITY_REPORT.json').write_text(json.dumps(report, indent=1))
print('wrote', V / 'INTEGRITY_REPORT.json')
