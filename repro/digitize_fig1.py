"""Digitise the FetchPush panel of SPReD Figure 1 (raster extracted with pdfimages).

    pdfimages -png -f 8 -l 8 docs/spred2509.15981v2.pdf /tmp/p8   # image 002 = FetchPush
    python -m repro.digitize_fig1 --image docs/paper_fig1_fetchpush.png --out docs/paper_fig1_fetchpush.csv

Axis calibration comes from the panel's grid lines (x: 0.25/0.75/1.00 at pixel
columns 229/466/585; y: 1.0/0.8/0.6/0.4/0.0 at rows 61/128/195/263/397). Each
method's MEAN line is found by its exact matplotlib colour (the SD bands are
alpha-blended and therefore lighter); per pixel column the median matching row is
taken, gaps where other lines cover it are linearly interpolated. Accuracy is about
+-0.02 success and +-0.01M steps, except AWAC-r (pink, close to the red band colour),
which is marked low_confidence. SD bands are not digitised.
"""
import argparse
import csv

import numpy as np
from PIL import Image

COLOURS = {  # matplotlib named colours used in the paper legend
    'td3': (0, 0, 0), 'qfilter': (0, 0, 255), 'rlpd': (0, 128, 0),
    'awac_r': (255, 192, 203), 'sprede': (165, 42, 42),
    'spredp': (255, 0, 0), 'ensqfilter': (255, 165, 0),
}
TOLERANCE = {'awac_r': 4}
X0, X1 = 110.25, 585.0          # pixel columns of 0.0 and 1.0 (x 1e6 env steps)
Y0, Y1 = 397.0, 61.0            # pixel rows of success 0.0 and 1.0


def digitise(image, method):
    a = np.asarray(Image.open(image).convert('RGB')).astype(int)
    dist = np.abs(a - np.array(COLOURS[method])).sum(2)
    mask = dist <= TOLERANCE.get(method, 12)
    mask[:int(Y1) - 8] = False          # title area
    mask[int(Y0) + 8:] = False          # x tick labels
    mask[:, :int(X0) + 2] = False       # y axis and labels
    xs, ys = [], []
    for col in range(int(X0) + 2, int(X1) + 1):
        rows = np.where(mask[:, col])[0]
        if len(rows):
            xs.append((col - X0) / (X1 - X0))
            ys.append((Y0 - np.median(rows)) / (Y0 - Y1))
    return np.asarray(xs), np.asarray(ys)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', default='docs/paper_fig1_fetchpush.png')
    parser.add_argument('--out', default='docs/paper_fig1_fetchpush.csv')
    parser.add_argument('--every', type=float, default=0.025, help='grid in 1e6 steps')
    args = parser.parse_args()
    grid = np.round(np.arange(args.every, 1.0 + 1e-9, args.every), 4)
    with open(args.out, 'w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['method', 'env_steps', 'mean_success', 'pixel_coverage', 'confidence'])
        for method in COLOURS:
            xs, ys = digitise(args.image, method)
            for x in grid:
                near = np.abs(xs - x) <= args.every / 2
                value = float(np.interp(x, xs, ys)) if len(xs) else float('nan')
                writer.writerow([method, int(round(x * 1e6)), round(min(max(value, 0.0), 1.0), 3),
                                 round(min(1.0, near.sum() / (args.every * (X1 - X0))), 2),
                                 'low' if method == 'awac_r' else 'normal'])
            print(method, 'pixels', len(xs))


if __name__ == '__main__':
    main()
