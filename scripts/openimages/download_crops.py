"""Download Open Images originals from the public S3 bucket, crop each box (square, +10% context), resize to 192 px."""
import csv, io, os, sys, time, urllib.request, collections
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
OUT = sys.argv[2]; S = 192
rows = list(csv.DictReader(open(sys.argv[1])))
if len(sys.argv) > 3: rows = rows[:int(sys.argv[3])]
by_img = collections.defaultdict(list)
for i, r in enumerate(rows): by_img[(r['image_id'], r['subset'])].append((i, r))
ctx = urllib.request.ssl.create_default_context(cafile=os.path.expanduser('~/.ccr/ca-bundle.crt')) if os.path.exists(os.path.expanduser('~/.ccr/ca-bundle.crt')) else None
def crop(im, r):
    W, H = im.size
    x0, y0, x1, y1 = (float(r[k]) for k in ('x0', 'y0', 'x1', 'y1'))
    cx, cy = (x0 + x1) / 2 * W, (y0 + y1) / 2 * H
    side = min(max((x1 - x0) * W, (y1 - y0) * H) * 1.1, W, H)
    l = min(max(cx - side / 2, 0), W - side); t = min(max(cy - side / 2, 0), H - side)
    return im.crop((round(l), round(t), round(l + side), round(t + side))).resize((S, S), Image.BICUBIC)
def job(key):
    img_id, subset = key
    sub = 'train' if subset == 'train' else subset
    url = f'https://open-images-dataset.s3.amazonaws.com/{sub}/{img_id}.jpg'
    for attempt in range(3):
        try:
            data = urllib.request.urlopen(url, timeout=60, context=ctx).read(); break
        except Exception as e:
            err = e; time.sleep(2)
    else:
        return key, f'ERR {err}'
    try:
        im = Image.open(io.BytesIO(data)); im = im.convert('RGB')
        out = []
        for i, r in by_img[key]:
            rot = float(r['rotation'] or 0)
            imr = im.rotate(-rot, expand=True) if rot else im  # rotation = clockwise degrees to display upright
            p = f"{r['subset']}/{r['cls']}/{img_id}_{i}.jpg"
            os.makedirs(os.path.join(OUT, os.path.dirname(p)), exist_ok=True)
            crop(imr, r).save(os.path.join(OUT, p), quality=92)
            out.append(p)
        return key, out
    except Exception as e:
        return key, f'ERR {e}'
t = time.time(); done = 0; errs = []
with ThreadPoolExecutor(48) as ex:
    for key, res in ex.map(job, list(by_img)):
        done += 1
        if isinstance(res, str): errs.append((key, res))
        if done % 2000 == 0: print(done, len(by_img), f'{done/(time.time()-t):.1f} img/s', len(errs), flush=True)
print('done', done, 'errors', len(errs), f'{time.time()-t:.0f}s'); open(os.path.join(OUT, 'download_errors.txt'), 'w').write('\n'.join(map(str, errs)))
