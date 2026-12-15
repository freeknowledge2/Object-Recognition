import csv, random, collections
random.seed(0)
rows = list(csv.DictReader(open('data/openimages_boxes_all.csv')))
CAP = {'train': 12000, 'validation': 300, 'test': 500}
by = collections.defaultdict(list)
for r in rows: by[(r['subset'], r['cls'])].append(r)
sel = []
for (s, c), rs in sorted(by.items()):
    # group boxes by image so that a capped selection keeps whole images (no image split across caps)
    imgs = collections.defaultdict(list)
    for r in rs: imgs[r['image_id']].append(r)
    ids = sorted(imgs); random.shuffle(ids); n = 0
    for i in ids:
        if n >= CAP[s]: break
        b = imgs[i] if s == 'train' else imgs[i][:1]  # one crop per image in eval splits
        sel += b; n += len(b)
print(collections.Counter((r['subset']) for r in sel))
rot = {}
need = {r['image_id'] for r in sel}
for r in csv.DictReader(open('data/openimages_meta/train-images-boxable-with-rotation.csv')):
    if r['ImageID'] in need and r['Rotation'] not in ('', '0.0'): rot[r['ImageID']] = r['Rotation']
print('rotated', len(rot))
with open('data/openimages_subset.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['image_id', 'subset', 'cls', 'label', 'x0', 'y0', 'x1', 'y1', 'rotation'])
    for r in sel: w.writerow([r['image_id'], r['subset'], r['cls'], r['label'], r['x0'], r['y0'], r['x1'], r['y1'], rot.get(r['image_id'], '0')])
