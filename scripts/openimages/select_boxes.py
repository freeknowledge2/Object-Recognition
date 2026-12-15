"""Select object boxes from Open Images for the 10 STL-10 classes."""
import csv, json, sys, collections, random
M = 'data/openimages_meta/'
names = {r[0]: r[1] for r in csv.reader(open(M + 'oidv7-class-descriptions-boxable.csv'))}
inv = {v: k for k, v in names.items()}
h = json.load(open(M + 'bbox_labels_600_hierarchy.json'))
def find(n, t):
    if n.get('LabelName') == t: return n
    for c in n.get('Subcategory', []):
        r = find(c, t)
        if r: return r
def subtree(t):
    out = {t}; n = find(h, t)
    for c in (n or {}).get('Subcategory', []): out |= subtree(c['LabelName'])
    return out
STL = ['airplane', 'bird', 'car', 'cat', 'deer', 'dog', 'horse', 'monkey', 'ship', 'truck']
src = {'airplane': ['Fixed-wing aircraft'], 'bird': ['Bird'], 'car': ['Car'], 'cat': ['Cat'], 'deer': ['Deer'],
       'dog': ['Dog'], 'horse': ['Horse'], 'monkey': ['Monkey'], 'ship': ['Boat'], 'truck': ['Truck']}
mid2cls = {}
for ci, c in enumerate(STL):
    for nm in src[c]:
        for m in subtree(inv[nm]): mid2cls[m] = ci
mid2cls.pop(inv['Van'], None)  # van is ambiguous between car and truck
# confusers: other vehicles/animals whose presence makes a crop ambiguous are only checked via overlap below
MIN_SIDE, MIN_AREA = 0.12, 0.03
def run(fn, subset):
    per_img = collections.defaultdict(list); classes_in_img = collections.defaultdict(set)
    for r in csv.DictReader(open(fn)):
        m = r['LabelName']
        if m not in mid2cls: continue
        c = mid2cls[m]; classes_in_img[r['ImageID']].add(c)
        x0, x1, y0, y1 = map(float, (r['XMin'], r['XMax'], r['YMin'], r['YMax']))
        if r['IsGroupOf'] == '1' or r['IsDepiction'] == '1' or r['IsInside'] == '1': continue
        w, hh = x1 - x0, y1 - y0
        if min(w, hh) < MIN_SIDE or w * hh < MIN_AREA: continue
        if r['IsTruncated'] == '1' and w * hh < 0.08: continue
        per_img[r['ImageID']].append((w * hh, c, x0, y0, x1, y1))
    rows = []
    for img, bs in per_img.items():
        if len(classes_in_img[img]) > 1: continue  # image holds two target classes -> skip
        bs.sort(reverse=True)
        for b in bs[:2]:  # at most 2 (largest) boxes per image
            rows.append([img, subset, STL[b[1]], b[1]] + [f'{v:.5f}' for v in b[2:]])
    return rows
out = []
for fn, s in [('oidv6-train-annotations-bbox.csv', 'train'), ('validation-annotations-bbox.csv', 'validation'), ('test-annotations-bbox.csv', 'test')]:
    rows = run(M + fn, s); out += rows
    cnt = collections.Counter(r[2] for r in rows); print(s, len(rows), dict(sorted(cnt.items())), flush=True)
with open('data/openimages_boxes_all.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['image_id', 'subset', 'cls', 'label', 'x0', 'y0', 'x1', 'y1']); w.writerows(out)
