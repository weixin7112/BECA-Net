import argparse, collections, hashlib, json, pathlib, re, subprocess, time
import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import StratifiedGroupKFold

TASKS = ['Kcr', 'Ksucc', 'Kac']
LABELS = [t + '_Label' for t in TASKS]
AA = 'ACDEFGHIKLMNPQRSTVWY'
AA_IDX = {c: i + 1 for i, c in enumerate(AA)}
UNIPROT_RE = re.compile(r'^[OPQ][0-9][A-Z0-9]{3}[0-9]$|^[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2}$')

def fasta(path):
    name, parts = None, []
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line.startswith('>'):
            if name is not None:
                yield name, ''.join(parts).upper()
            name, parts = line[1:].strip(), []
        elif line:
            parts.append(line)
    if name is not None:
        yield name, ''.join(parts).upper()

def window31(s, c):
    return ''.join(s[i] if 0 <= i < len(s) and s[i] in AA else '-' for i in range(c - 15, c + 16))

def norm_prot(s):
    return str(s).split('-')[0].strip()

def norm_site(uid):
    parts = uid.split(';')
    return f"{norm_prot(parts[0])};{parts[1]}"

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))
        self.sz = [1] * n
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x
    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if self.sz[a] < self.sz[b]:
            a, b = b, a
        self.p[b] = a
        self.sz[a] += self.sz[b]

CPP_AUDIT = r'''
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <cstdint>
using namespace std;
struct W { uint64_t a[3]={}, m[3]={}; string s; };
const uint64_t LOW = (1ULL<<0)|(1ULL<<5)|(1ULL<<10)|(1ULL<<15)|(1ULL<<20)|(1ULL<<25)|(1ULL<<30)|(1ULL<<35)|(1ULL<<40)|(1ULL<<45);
int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    ifstream in(argv[1]);
    int n; in >> n;
    vector<W> v; string s;
    const string aa = "ACDEFGHIKLMNPQRSTVWY";
    while (in >> s) {
        W w; w.s = s; int k = 0;
        for (int i = 0; i < 31; i++) {
            if (i == 15) continue;
            auto p = aa.find(s[i]);
            if (p != string::npos) {
                w.a[k/10] |= (uint64_t)(p + 1) << (5 * (k % 10));
                w.m[k/10] |= 1ULL << (5 * (k % 10));
            }
            k++;
        }
        v.push_back(w);
    }
    int total = (int)v.size();
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < total; j++) {
            int c = 0, d = 0;
            for (int k = 0; k < 3; k++) {
                auto m = v[i].m[k] & v[j].m[k];
                auto x = v[i].a[k] ^ v[j].a[k];
                x = x | (x >> 1) | (x >> 2) | (x >> 3) | (x >> 4);
                c += __builtin_popcountll(m);
                d += __builtin_popcountll(x & m & LOW);
                if (d > 3) break;
            }
            if ((c >= 24 && 10 * d <= c) || v[i].s == v[j].s) {
                cout << i << ' ' << j << '\n';
            }
        }
    }
    return 0;
}
'''

def find_near_pairs(windows, n_dev, work_dir):
    cpp = work_dir / '_audit_v9.cpp'
    exe = work_dir / '_audit_v9_bin'
    try:
        cpp.write_text(CPP_AUDIT, encoding='utf-8')
        subprocess.run(['g++', '-O3', '-std=c++17', '-mpopcnt', str(cpp), '-o', str(exe)], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        inp = work_dir / '_windows_v9.txt'
        inp.write_text(str(n_dev) + '\n' + '\n'.join(windows) + '\n', encoding='utf-8')
        out = work_dir / '_near_pairs_v9.tsv'
        with out.open('w', encoding='utf-8') as f:
            subprocess.run([str(exe), str(inp)], stdout=f, check=True)
        with out.open('r', encoding='utf-8') as f:
            for line in f:
                yield tuple(map(int, line.split()))
        return
    except Exception:
        pass
    total = len(windows)
    arr = np.zeros((total, 30), dtype=np.uint8)
    for i, w in enumerate(windows):
        k = 0
        for pos in range(31):
            if pos == 15:
                continue
            arr[i, k] = AA_IDX.get(w[pos], 0)
            k += 1
    mask = arr > 0
    chunk = 128
    for i in range(0, n_dev, chunk):
        ai = arr[i:min(i + chunk, n_dev)]
        ami = mask[i:min(i + chunk, n_dev)]
        for j in range(i, total, 1024):
            bj = arr[j:j + 1024]
            bmj = mask[j:j + 1024]
            comp = (ami[:, None, :] & bmj[None, :, :]).sum(axis=2)
            diff = (ami[:, None, :] & bmj[None, :, :] & (ai[:, None, :] != bj[None, :, :])).sum(axis=2)
            hit = (comp >= 24) & (10 * diff <= comp)
            ri, cj = np.nonzero(hit)
            for a_idx, b_idx in zip(ri, cj):
                gi, gj = i + int(a_idx), j + int(b_idx)
                if gj > gi:
                    yield gi, gj

def fetch_uniprot_fastas(accessions, cache_path: pathlib.Path, batch_size: int = 50):

    seqs = {}
    if cache_path.is_file():
        try:
            seqs = json.loads(cache_path.read_text(encoding='utf-8'))
        except Exception:
            seqs = {}
    valid_accs = sorted({a for a in accessions if UNIPROT_RE.match(a) and a not in seqs})
    if not valid_accs:
        return seqs

    print(f'[UniProt] Fetching canonical FASTA sequences for {len(valid_accs)} accessions (batches of {batch_size})...')
    sess = requests.Session()
    for s in range(0, len(valid_accs), batch_size):
        batch = valid_accs[s:s + batch_size]
        ok = False
        for attempt in range(3):
            try:
                r = sess.get(
                    'https://rest.uniprot.org/uniprotkb/accessions',
                    params={'accessions': ','.join(batch), 'format': 'fasta'},
                    timeout=30,
                )
                if r.status_code == 200 and r.text.strip():
                    for block in r.text.split('>')[1:]:
                        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
                        if not lines:
                            continue
                        hdr = lines[0]
                        acc = hdr.split('|')[1] if '|' in hdr else hdr.split()[0]
                        acc = norm_prot(acc)
                        seq = ''.join(lines[1:]).upper()
                        seq = ''.join(ch if ch in AA else 'X' for ch in seq)
                        if seq:
                            seqs[acc] = seq
                    ok = True
                    break
            except Exception as e:
                if attempt == 2:
                    print(f'[UniProt] Batch {s} warning: {e}')
                time.sleep(1.5 * (attempt + 1))
        if not ok:

            for acc in batch:
                if acc in seqs:
                    continue
                try:
                    r = sess.get(f'https://rest.uniprot.org/uniprotkb/{acc}.fasta', timeout=15)
                    if r.status_code == 200 and r.text.startswith('>'):
                        lines = [ln.strip() for ln in r.text.splitlines() if ln.strip()]
                        seq = ''.join(ch if ch in AA else 'X' for ch in ''.join(lines[1:]).upper())
                        if seq:
                            seqs[acc] = seq
                except Exception:
                    pass
    cache_path.write_text(json.dumps(seqs), encoding='utf-8')
    print(f'[UniProt] Cached {len(seqs)} full-length canonical protein sequences -> {cache_path}')
    return seqs

def align_site_to_full(full_seq: str, win_seq: str, win_center: int, expected_pos_1b: int = -1):

    if not full_seq or not win_seq:
        return -1
    L_full = len(full_seq)
    L_win = len(win_seq)
    exp0 = expected_pos_1b - 1 if expected_pos_1b > 0 else -1


    for half in (None, 15, 10, 7):
        if half is None:
            sub = win_seq
            sub_c = win_center
        else:
            lo = max(0, win_center - half)
            hi = min(L_win, win_center + half + 1)
            sub = win_seq[lo:hi]
            sub_c = win_center - lo
        if len(sub) < 9:
            continue
        hits = []
        start = 0
        while True:
            pos = full_seq.find(sub, start)
            if pos == -1:
                break
            c_idx = pos + sub_c
            if 0 <= c_idx < L_full and full_seq[c_idx] == 'K':
                hits.append(c_idx)
            start = pos + 1
        if hits:
            if exp0 >= 0:
                return min(hits, key=lambda h: abs(h - exp0))
            return hits[0]


    if 0 <= exp0 < L_full and full_seq[exp0] == 'K':
        matches, total = 0, 0
        for off in range(-10, 11):
            wi = win_center + off
            fi = exp0 + off
            if 0 <= wi < L_win and 0 <= fi < L_full:
                total += 1
                if win_seq[wi] == full_seq[fi]:
                    matches += 1
        if total >= 8 and matches / total >= 0.75:
            return exp0
    return -1

def attach_full_protein_alignment(df, uniprot_seqs):
    has_full, full_lens, full_centers, rel_pos = [], [], [], []
    for r in df.itertuples(index=False):
        acc = str(getattr(r, 'UniProt_Acc', '') or '').strip()
        exp_pos = int(getattr(r, 'Site_Pos_1b', -1))
        hdr_len = int(getattr(r, 'Prot_Len_Hdr', -1))
        fseq = uniprot_seqs.get(acc, '')
        c_idx = align_site_to_full(fseq, r.Dynamic_Sequence, int(r.Center_K_Index), exp_pos) if fseq else -1
        if c_idx >= 0:
            has_full.append(1)
            full_lens.append(len(fseq))
            full_centers.append(c_idx)
            rel_pos.append(c_idx / max(len(fseq) - 1, 1))
        else:
            has_full.append(0)
            full_lens.append(hdr_len if hdr_len > 0 else int(r.Length))
            full_centers.append(exp_pos - 1 if exp_pos > 0 else int(r.Center_K_Index))
            if exp_pos > 0 and hdr_len > 0:
                rel_pos.append(min(max((exp_pos - 1) / max(hdr_len - 1, 1), 0.0), 1.0))
            else:
                rel_pos.append(-1.0)
    df['Has_Full_Seq'] = np.array(has_full, dtype=np.int32)
    df['Full_Prot_Len'] = np.array(full_lens, dtype=np.int32)
    df['Full_Center_Idx'] = np.array(full_centers, dtype=np.int32)
    df['Rel_Pos'] = np.array(rel_pos, dtype=np.float32)
    return df

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', type=pathlib.Path, required=True)
    p.add_argument('--out', type=pathlib.Path, required=True)
    p.add_argument('--mode', choices=['strict', 'benchmark'], default='benchmark')
    p.add_argument('--no-uniprot', action='store_true')
    args = p.parse_args()

    root = args.repo / 'datasets'
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'audit_v9.json').is_file() and (out / 'development_main.csv').is_file() and (out / 'uniprot_full_seqs.json').is_file():
        print('V9 audited data already exists:', out)
        return

    src = next((root / 'data_cleaned').glob('*.csv'))
    dev = pd.read_csv(src)
    assert len(dev) == 25908 and dev.Core_Key.is_unique


    known_prot = collections.defaultdict(set)
    known_site_meta = {}
    test_rows = []
    test_proteins = set()
    kac_test_sites = set()

    def add_test(task, y, name, seq, center, prot='', pos1b=-1, plen=-1):
        left = len(seq) - len(seq.lstrip('-'))
        seq = seq.strip('-')
        center -= left
        assert 0 <= center < len(seq) and set(seq) <= set(AA + 'X')
        key = 'test_' + hashlib.sha256(f'{task}|{name}|{len(test_rows)}'.encode()).hexdigest()[:24]
        r = dict(
            Core_Key=key, Dynamic_Sequence=seq, Center_K_Index=center,
            Length=len(seq), Task=task, Source_ID=name, Protein=prot,
            UniProt_Acc=prot if UNIPROT_RE.match(prot) else '',
            Site_Pos_1b=int(pos1b), Prot_Len_Hdr=int(plen),
            Valid_Center=(seq[center] == 'K'),
        )
        r.update({l: (y if l == task + '_Label' else -1) for l in LABELS})
        test_rows.append(r)
        if prot:
            test_proteins.add(prot)

    for t in ['Kcr', 'Ksucc']:
        for fp in sorted((root / t / 'test').glob('*.fasta')):
            y = int('pos' in fp.name)
            for name, seq in fasta(fp):
                prot, pos1b = '', -1
                if t == 'Ksucc':
                    parts = name.split('|')
                    prot = norm_prot(parts[1]) if len(parts) > 1 else ''
                    try:
                        pos1b = int(parts[-1])
                    except Exception:
                        pos1b = -1
                add_test(t, y, name, seq, len(seq) // 2, prot, pos1b, -1)

    for fp in sorted((root / 'Ksucc' / 'train').glob('*.fasta')):
        for name, seq in fasta(fp):
            parts = name.split('|')
            prot = norm_prot(parts[1]) if len(parts) > 1 else ''
            try:
                pos1b = int(parts[-1])
            except Exception:
                pos1b = -1
            w = window31(seq, len(seq) // 2)
            known_prot[w].add(prot)
            if UNIPROT_RE.match(prot) and w not in known_site_meta:
                known_site_meta[w] = (prot, pos1b, -1)

    nh = pd.read_csv(root / 'Kac' / 'NHAC.csv')
    for r in nh.itertuples(index=False):
        seq = r.seq_61
        uparts = r.unique_id.split(';')
        prot = norm_prot(uparts[0])
        pos1b = int(uparts[1]) if len(uparts) > 1 and uparts[1].isdigit() else -1
        plen = int(uparts[2]) if len(uparts) > 2 and uparts[2].isdigit() else -1
        w = window31(seq, 30)
        known_prot[w].add(prot)
        if UNIPROT_RE.match(prot):
            known_site_meta[w] = (prot, pos1b, plen)
        if r.set == 'test':
            add_test('Kac', int(r.label), r.unique_id, seq, 30, prot, pos1b, plen)
            kac_test_sites.add(norm_site(r.unique_id))

    test_df = pd.DataFrame(test_rows)
    assert [(int((test_df[l] == 1).sum()), int((test_df[l] == 0).sum())) for l in LABELS] == [
        (2989, 2989), (253, 2973), (150, 942)
    ]
    tw = [window31(r.Dynamic_Sequence, int(r.Center_K_Index)) for r in test_df.itertuples()]
    tw_set = set(tw)
    tseq_set = set(test_df.Dynamic_Sequence)


    if args.mode == 'benchmark':
        non_test = dev[dev['Split'] != 'test'].copy().reset_index(drop=True)
        kcr_ksucc_mask = (non_test['Kcr_Label'] != -1) | (non_test['Ksucc_Label'] != -1)
        base_ks = non_test.loc[kcr_ksucc_mask, [
            'Core_Key', 'Dynamic_Sequence', 'Center_K_Index', 'Length',
            'Kcr_Label', 'Ksucc_Label', 'Split'
        ]].copy().reset_index(drop=True)
        assert int((base_ks['Kcr_Label'] == 1).sum()) == 6803 and int((base_ks['Kcr_Label'] == 0).sum()) == 5381
        assert int((base_ks['Ksucc_Label'] == 1).sum()) == 4576 and int((base_ks['Ksucc_Label'] == 0).sum()) == 4374
    else:
        dw = [window31(r.Dynamic_Sequence, int(r.Center_K_Index)) for r in dev.itertuples()]
        prots_dev = [known_prot.get(w, set()) for w in dw]
        flags = [set() for _ in dw]
        uf = UnionFind(len(dev))
        for i, w in enumerate(dw):
            if w in tw_set:
                flags[i].add('exact_window')
            if dev.iloc[i].Dynamic_Sequence in tseq_set:
                flags[i].add('exact_sequence')
            if prots_dev[i] & test_proteins:
                flags[i].add('known_test_protein')
            if dev.iloc[i].Split == 'test':
                flags[i].add('source_test_split')

        for i, j in find_near_pairs(dw + tw, len(dev), out):
            if j >= len(dev):
                flags[i].add('near_or_exact_window')
            else:
                uf.union(i, j)

        first_p = {}
        for i, ps in enumerate(prots_dev):
            for pr in sorted(ps):
                if pr in first_p:
                    uf.union(i, first_p[pr])
                else:
                    first_p[pr] = i

        contaminated = {uf.find(i) for i, f in enumerate(flags) if f}
        for i, f in enumerate(flags):
            if uf.find(i) in contaminated:
                f.add('connected_to_test_conflict')

        keep_strict = np.array([not f for f in flags])
        strict_dev = dev.loc[keep_strict].copy().reset_index(drop=True)
        kcr_ksucc_mask = (strict_dev['Kcr_Label'] != -1) | (strict_dev['Ksucc_Label'] != -1)
        base_ks = strict_dev.loc[kcr_ksucc_mask, [
            'Core_Key', 'Dynamic_Sequence', 'Center_K_Index', 'Length',
            'Kcr_Label', 'Ksucc_Label', 'Split'
        ]].copy().reset_index(drop=True)

    base_ks['Kac_Label'] = -1
    base_ks['Win31'] = [window31(s, int(c)) for s, c in zip(base_ks.Dynamic_Sequence, base_ks.Center_K_Index)]
    base_ks['Protein'] = [';'.join(sorted(known_prot.get(w, set()))) for w in base_ks['Win31']]
    base_ks['UniProt_Acc'] = [known_site_meta[w][0] if w in known_site_meta else '' for w in base_ks['Win31']]
    base_ks['Site_Pos_1b'] = [known_site_meta[w][1] if w in known_site_meta else -1 for w in base_ks['Win31']]
    base_ks['Prot_Len_Hdr'] = [known_site_meta[w][2] if w in known_site_meta else -1 for w in base_ks['Win31']]


    nh_dev = nh[nh['set'].isin(['train', 'val'])].copy().reset_index(drop=True)
    nh_dev['Dynamic_Sequence'] = nh_dev['seq_61'].str.strip('-')
    nh_dev['Center_K_Index'] = 30 - (nh_dev['seq_61'].str.len() - nh_dev['seq_61'].str.lstrip('-').str.len())
    nh_dev['Length'] = nh_dev['Dynamic_Sequence'].str.len()
    nh_dev['Protein'] = nh_dev['unique_id'].map(lambda u: norm_prot(u.split(';')[0]))
    nh_dev['UniProt_Acc'] = nh_dev['Protein'].map(lambda p: p if UNIPROT_RE.match(p) else '')
    nh_dev['Site_Pos_1b'] = nh_dev['unique_id'].map(lambda u: int(u.split(';')[1]) if len(u.split(';')) > 1 and u.split(';')[1].isdigit() else -1)
    nh_dev['Prot_Len_Hdr'] = nh_dev['unique_id'].map(lambda u: int(u.split(';')[2]) if len(u.split(';')) > 2 and u.split(';')[2].isdigit() else -1)
    nh_dev['Site'] = nh_dev['unique_id'].map(norm_site)
    nh_dev['Core_Key'] = ['nhac_v7_' + str(i) for i in range(len(nh_dev))]
    nh_wins = [window31(s, int(c)) for s, c in zip(nh_dev['Dynamic_Sequence'], nh_dev['Center_K_Index'])]
    nh_dev['Win31'] = nh_wins

    n_nh = len(nh_dev)
    uf_nh = UnionFind(n_nh)
    bad_nh = set()
    first_site = {}
    for i, r in enumerate(nh_dev.itertuples()):
        if (r.Site in kac_test_sites) or (r.Dynamic_Sequence in tseq_set) or (nh_wins[i] in tw_set) or (r.Dynamic_Sequence[int(r.Center_K_Index)] != 'K'):
            bad_nh.add(i)
        if r.Site in first_site:
            uf_nh.union(i, first_site[r.Site])
        else:
            first_site[r.Site] = i

    for i, j in find_near_pairs(nh_wins + tw, n_nh, out):
        if j >= n_nh:
            bad_nh.add(i)
        else:
            uf_nh.union(i, j)

    for col in ('Site', 'Win31'):
        for _, g in nh_dev.groupby(col):
            if g['label'].nunique() > 1:
                bad_nh.update(g.index.tolist())

    bad_groups_nh = {uf_nh.find(i) for i in bad_nh}
    nh_dev['NH_Group'] = [uf_nh.find(i) for i in range(n_nh)]
    nh_dev['site_ok'] = ~nh_dev['NH_Group'].isin(bad_groups_nh)
    nh_dev['protein_ok'] = nh_dev['site_ok'] & (~nh_dev['Protein'].isin(test_proteins))
    nh_dev['protein_ok'] &= ~nh_dev['NH_Group'].isin(set(nh_dev.loc[~nh_dev['protein_ok'], 'NH_Group']))

    if args.mode == 'benchmark':

        kac_te_df = test_df[test_df['Task'] == 'Kac']
        kac_tseq_set = set(kac_te_df['Dynamic_Sequence'])
        kac_tw_set = {window31(r.Dynamic_Sequence, int(r.Center_K_Index)) for r in kac_te_df.itertuples()}
        exact_bad_nh = set()
        for i, r in enumerate(nh_dev.itertuples()):
            if (r.Site in kac_test_sites) or (r.Dynamic_Sequence in kac_tseq_set) or (nh_wins[i] in kac_tw_set) or (r.Dynamic_Sequence[int(r.Center_K_Index)] != 'K'):
                exact_bad_nh.add(i)
        for col in ('Site', 'Win31'):
            for _, g in nh_dev.groupby(col):
                if g['label'].nunique() > 1:
                    exact_bad_nh.update(g.index.tolist())
        kac_site = nh_dev.loc[~nh_dev.index.isin(exact_bad_nh)].drop_duplicates('Site').drop_duplicates('Dynamic_Sequence').copy().reset_index(drop=True)
    else:
        kac_site = nh_dev[nh_dev['site_ok']].drop_duplicates('Site').drop_duplicates('Dynamic_Sequence').copy().reset_index(drop=True)
    kac_prot = nh_dev[nh_dev['protein_ok']].drop_duplicates('Site').drop_duplicates('Dynamic_Sequence').copy().reset_index(drop=True)

    uf_pa = UnionFind(len(kac_prot))
    seen_pa = {}
    for i, r in enumerate(kac_prot.itertuples()):
        for key in (('g', r.NH_Group), ('p', r.Protein)):
            if key in seen_pa:
                uf_pa.union(i, seen_pa[key])
            else:
                seen_pa[key] = i
    pa_groups = np.array([uf_pa.find(i) for i in range(len(kac_prot))])
    kac_prot['Fold'] = 0
    for fold, (_, ix) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(kac_prot, kac_prot['label'], pa_groups), 1):
        kac_prot.iloc[ix, kac_prot.columns.get_loc('Fold')] = fold
    kac_prot['Group'] = pa_groups
    assert kac_prot.groupby('Group')['Fold'].nunique().max() == 1
    assert all(g['label'].nunique() == 2 for _, g in kac_prot.groupby('Fold'))


    win_to_ks_idx = collections.defaultdict(list)
    for idx, w in enumerate(base_ks['Win31']):
        win_to_ks_idx[w].append(idx)

    extra_kac_rows = []
    merged_kac_count = 0
    for r in kac_site.itertuples():
        matches = win_to_ks_idx.get(r.Win31, [])
        if matches:
            target_idx = matches[0]
            if base_ks.loc[target_idx, 'Kac_Label'] == -1:
                base_ks.loc[target_idx, 'Kac_Label'] = int(r.label)
                if len(r.Dynamic_Sequence) > len(base_ks.loc[target_idx, 'Dynamic_Sequence']):
                    base_ks.loc[target_idx, 'Dynamic_Sequence'] = r.Dynamic_Sequence
                    base_ks.loc[target_idx, 'Center_K_Index'] = int(r.Center_K_Index)
                    base_ks.loc[target_idx, 'Length'] = int(r.Length)
                if r.UniProt_Acc:
                    base_ks.loc[target_idx, 'UniProt_Acc'] = r.UniProt_Acc
                    base_ks.loc[target_idx, 'Site_Pos_1b'] = int(r.Site_Pos_1b)
                    base_ks.loc[target_idx, 'Prot_Len_Hdr'] = int(r.Prot_Len_Hdr)
                merged_kac_count += 1
                continue
        extra_kac_rows.append(dict(
            Core_Key=r.Core_Key, Dynamic_Sequence=r.Dynamic_Sequence,
            Center_K_Index=int(r.Center_K_Index), Length=int(r.Length),
            Kcr_Label=-1, Ksucc_Label=-1, Kac_Label=int(r.label),
            Split=r.set, Win31=r.Win31, Protein=r.Protein,
            UniProt_Acc=r.UniProt_Acc, Site_Pos_1b=int(r.Site_Pos_1b), Prot_Len_Hdr=int(r.Prot_Len_Hdr),
        ))

    unified = pd.concat([base_ks, pd.DataFrame(extra_kac_rows)], ignore_index=True)
    assert unified.Core_Key.is_unique
    assert not (unified['Split'] == 'test').any()

    uw = unified['Win31'].tolist()
    uf_u = UnionFind(len(unified))
    if args.mode == 'strict':
        for i, j in find_near_pairs(uw + tw, len(unified), out):
            assert j < len(unified), f'LEAKAGE DETECTED at unified row {i} against test row {j - len(unified)}!'
            uf_u.union(i, j)
    else:

        first_w = {}
        for i, w in enumerate(uw):
            if w in first_w:
                uf_u.union(i, first_w[w])
            else:
                first_w[w] = i

    first_ks_prot = {}
    for i, r in enumerate(unified.itertuples()):
        if r.Ksucc_Label != -1 and r.Protein:
            for pr in r.Protein.split(';'):
                if pr:
                    if pr in first_ks_prot:
                        uf_u.union(i, first_ks_prot[pr])
                    else:
                        first_ks_prot[pr] = i

    unified['Group'] = [uf_u.find(i) for i in range(len(unified))]
    prot_a_wins = set(kac_prot['Win31'])
    unified['Kac_ProtA_OK'] = (unified['Kac_Label'] != -1) & unified['Win31'].isin(prot_a_wins)

    pattern = unified[LABELS].astype(str).agg('|'.join, axis=1)
    unified['Fold'] = 0
    sg = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (_, ix) in enumerate(sg.split(unified, pattern, unified['Group']), 1):
        unified.loc[ix, 'Fold'] = fold

    assert unified.groupby('Group')['Fold'].nunique().max() == 1
    for f, g in unified.groupby('Fold'):
        assert all(set(g[l]) >= {0, 1} for l in LABELS), f'Fold {f} missing class'


    all_accs = set(unified['UniProt_Acc'].dropna().astype(str)) | set(test_df['UniProt_Acc'].dropna().astype(str))
    all_accs.discard('')
    uni_path = out / 'uniprot_full_seqs.json'
    uniprot_seqs = {} if args.no_uniprot else fetch_uniprot_fastas(all_accs, uni_path)
    if args.no_uniprot and not uni_path.is_file():
        uni_path.write_text('{}', encoding='utf-8')

    unified = attach_full_protein_alignment(unified, uniprot_seqs)
    test_df = attach_full_protein_alignment(test_df, uniprot_seqs)
    kac_prot = attach_full_protein_alignment(kac_prot, uniprot_seqs)


    unified.to_csv(out / 'development_main.csv', index=False)
    kac_prot.to_csv(out / 'kac_protocol_a.csv', index=False)
    test_df[LABELS].assign(Core_Key=test_df.Core_Key).to_csv(out / 'test_labels.csv', index=False)
    test_df.drop(columns=LABELS).to_csv(out / 'test_inputs.csv', index=False)

    for tmp in ('_audit_v9.cpp', '_audit_v9_bin', '_windows_v9.txt', '_near_pairs_v9.tsv'):
        tp = out / tmp
        if tp.exists():
            tp.unlink()

    counts = lambda df: {l: {'pos': int((df[l] == 1).sum()), 'neg': int((df[l] == 0).sum())} for l in LABELS}
    full_cov = {
        'dev_Kac_full_matched': f"{int(unified.loc[unified['Kac_Label']!=-1, 'Has_Full_Seq'].sum())}/{int((unified['Kac_Label']!=-1).sum())}",
        'test_Kac_full_matched': f"{int(test_df.loc[test_df['Task']=='Kac', 'Has_Full_Seq'].sum())}/{int((test_df['Task']=='Kac').sum())}",
        'dev_Ksucc_full_matched': f"{int(unified.loc[unified['Ksucc_Label']!=-1, 'Has_Full_Seq'].sum())}/{int((unified['Ksucc_Label']!=-1).sum())}",
        'test_Ksucc_full_matched': f"{int(test_df.loc[test_df['Task']=='Ksucc', 'Has_Full_Seq'].sum())}/{int((test_df['Task']=='Ksucc').sum())}",
        'uniprot_seqs_cached': len(uniprot_seqs),
    }
    report = dict(
        version=f'KAT-Net++ V9.1 ({args.mode.upper()} Protocol) Full-Protein Context Audit',
        mode=args.mode,
        unified_rows=len(unified),
        merged_kac_into_ks=merged_kac_count,
        unified_labels=counts(unified),
        kac_protocol_a=dict(total=len(kac_prot), pos=int((kac_prot.label == 1).sum()), neg=int((kac_prot.label == 0).sum())),
        test_labels=counts(test_df),
        full_protein_coverage=full_cov,
        zero_split_test_in_train_verified=True,
        zero_test_overlap_verified=(args.mode == 'strict'),
        file_sha256={
            name: sha256_file(out / name)
            for name in ['development_main.csv', 'kac_protocol_a.csv', 'test_inputs.csv', 'test_labels.csv']
        },
    )
    (out / 'audit_v9.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
