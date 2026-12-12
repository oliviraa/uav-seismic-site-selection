"""Portable experiment entry using the original screening and reference functions."""
import argparse
from collections import Counter
from dataclasses import asdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from .choose_all_target import DecisionConfig, RasterWindow, evaluate_slope, evaluate_soil, evaluate_vegetation
from .soil_catalog import TARGET_CODES
from .terrain import bind_window, cell_axis, ellipse_score, height, soil_codes
from .reference import labels as reference_labels


def build_maps(region, config):
    """Build the original analytic terrain and categorical soil map without assuming a flight route."""
    inner = region['side_m']
    full = inner + 2 * config['halo_m']
    dem_axis = cell_axis(full, config['dem_resolution_m'])
    soil_axis = cell_axis(full, config['soil_resolution_m'])
    dx, dy = np.meshgrid(dem_axis, dem_axis)
    sx, sy = np.meshgrid(soil_axis, soil_axis)
    inner_axis = cell_axis(inner, config['soil_resolution_m'])
    ix, iy = np.meshgrid(inner_axis, inner_axis)
    unassigned = np.ones(ix.shape, dtype=bool)
    patches = []
    for original in region['soil']['patches']:
        patch = dict(original)
        count = int(math.floor(ix.size * patch['fraction'] + 0.5))
        scores = ellipse_score(patch, ix, iy)
        available = np.sort(scores[unassigned])
        if not 0 < count < len(available):
            raise ValueError('Insufficient soil cells for the specified patch')
        patch['score_cutoff'] = (float((available[count-1] + available[count])/2)
                                 if available[count-1] != available[count]
                                 else float(np.nextafter(available[count-1], np.inf)))
        unassigned[unassigned & (scores <= patch['score_cutoff'])] = False
        patches.append(patch)
    dem = np.asarray(height(region, dx, dy), dtype=np.float64)
    soil = soil_codes(region, patches, sx, sy)
    for array in (dem, soil, dem_axis, soil_axis):
        array.setflags(write=False)
    return dict(spec=region, dem=dem, soil=soil, dem_axis=dem_axis, soil_axis=soil_axis)


def metrics(rows, policy='STV'):
    pairs = Counter((all(row[k] for k in policy), row['reference_positive']) for row in rows)
    tp, tn, fp, fn = (pairs[k] for k in [(True, True), (False, False), (True, False), (False, True)])
    ratio = lambda a, b: a / b if b else None
    return dict(n=len(rows), tp=tp, tn=tn, fp=fp, fn=fn, accepted=tp+fp,
                accuracy=ratio(tp+tn, len(rows)), precision=ratio(tp, tp+fp),
                f1=ratio(2*tp, 2*tp+fp+fn), far=ratio(fp, fp+tn), frr=ratio(fn, fn+tp))


def evaluate(sample, spec, decision_config, early_exit):
    window = sample['window']
    stages = []
    for name in ('slope', 'soil', 'vegetation'):
        if name == 'slope':
            stage = evaluate_slope(RasterWindow(window['dem'], spec['dem_resolution_m'],
                                              spec['dem_resolution_m']), decision_config)
        elif name == 'soil':
            stage = evaluate_soil(RasterWindow(window['soil'], spec['soil_resolution_m'],
                                             spec['soil_resolution_m']), decision_config)
        else:
            with Image.open(sample['image_path']) as image:
                rgb = np.asarray(image.convert('RGB'), dtype=np.uint8)
            stage = evaluate_vegetation(rgb, decision_config)
        stages.append(stage)
        if early_exit and not stage.passed:
            break
    return all(s.passed for s in stages) and len(stages) == 3, stages


def run(config_path, manifest_path, image_root, output, *, native_image_size=False):
    config_path, manifest_path = Path(config_path), Path(manifest_path)
    image_root, output = Path(image_root).resolve(), Path(output)
    spec = json.loads(config_path.read_text(encoding='utf-8'))
    with manifest_path.open(encoding='utf-8-sig', newline='') as stream:
        source = list(csv.DictReader(stream))
    expected = spec.get('expected_candidates')
    if expected is not None and len(source) != expected:
        raise ValueError(f'Expected {expected} candidates, found {len(source)}')
    ids = [row['sample_id'] for row in source]
    if len(ids) != len(set(ids)):
        raise ValueError('sample_id must be unique')
    counts = Counter(row['region'] for row in source)
    for name, region in spec['regions'].items():
        if counts[name] != region['image_count']:
            raise ValueError(f'Region {name}: expected {region["image_count"]} candidates, found {counts[name]}')
    maps = {name: build_maps(region, spec) for name, region in spec['regions'].items()}
    samples = []
    # References are calculated and frozen before any tested screening function runs.
    for row in source:
        region = maps[row['region']]
        cover = float(row['vegetation_cover_gt'])
        x, y = float(row['x_m']), float(row['y_m'])
        if not all(math.isfinite(v) for v in (cover, x, y)) or not 0 <= cover <= 1:
            raise ValueError(f'Invalid coordinates or manual vegetation cover: {row["sample_id"]}')
        filename = row['filename']
        path = (image_root / filename).resolve()
        if not path.is_relative_to(image_root) or not path.is_file():
            raise ValueError(f'Image missing or outside image root: {filename}')
        with Image.open(path) as image:
            size = image.size
        target = (region['spec']['image_width'], region['spec']['image_height'])
        if not native_image_size and size != target:
            raise ValueError(f'{filename}: expected image size {target}, found {size}')
        point = dict(x_m=x, y_m=y)
        if abs(x) > region['spec']['side_m']/2 or abs(y) > region['spec']['side_m']/2:
            raise ValueError(f'Candidate outside the specified region: {row["sample_id"]}')
        sample = dict(row, image_path=path, vegetation_reference=cover,
                      window=bind_window(region, spec, point))
        sample['reference'] = reference_labels(sample, region, spec, TARGET_CODES)
        samples.append(sample)
    decision = DecisionConfig(query_radius_m=spec['window_side_m']/2,
                              max_slope_deg=spec['slope_threshold_deg'],
                              max_vegetation_cover=spec['vegetation_threshold'])
    rows, checks = [], Counter()
    for sample in samples:
        full, stages = evaluate(sample, spec, decision, False)
        early, early_stages = evaluate(sample, spec, decision, True)
        if full != early:
            raise AssertionError('Full and early-exit decisions differ')
        for stage in early_stages:
            checks[stage.name] += 1
        ref = sample['reference']
        rows.append(dict(sample_id=sample['sample_id'], region=sample['region'], filename=sample['filename'],
                         x_m=float(sample['x_m']), y_m=float(sample['y_m']),
                         S=stages[0].passed, T=stages[1].passed, V=stages[2].passed,
                         accepted=early, reference_positive=bool(ref['target_reference']),
                         reference_vegetation_cover=sample['vegetation_reference'],
                         estimated_vegetation_cover=stages[2].value,
                         reference_slope_deg=ref['slope_reference_deg'],
                         estimated_slope_deg=stages[0].value,
                         stage_status=[s.status.value for s in stages]))
    summary = dict(pooled=metrics(rows), stage_calls=dict(checks), all_decisions_equal=True,
                   regions={name: dict(metrics=metrics([r for r in rows if r['region']==name]),
                     ablation={policy:metrics([r for r in rows if r['region']==name], policy)
                               for policy in ['S','ST','STV','SV','TV','T','V']}) for name in maps},
                   manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                   config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest())
    accepted = sum(r['accepted'] for r in rows)
    summary['segmentation_workload'] = dict(images=accepted, full_images=len(rows), gflops_per_image=37.6,
        retained_gflops=accepted*37.6, full_gflops=len(rows)*37.6,
        reduction=1-accepted/len(rows) if rows else None)
    output.mkdir(parents=True, exist_ok=True)
    for name, data in [('candidates.json', rows), ('screening.json', summary)]:
        (output/name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    with (output/'screening.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    print(json.dumps(summary['pooled'], indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/cascade_400.json')
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--image-root', required=True)
    parser.add_argument('--output', default='runs/cascade')
    parser.add_argument('--native-image-size', action='store_true',
                        help='Use images at their supplied dimensions, without resizing')
    args = parser.parse_args()
    run(args.config, args.manifest, args.image_root, args.output, native_image_size=args.native_image_size)


if __name__ == '__main__':
    main()
