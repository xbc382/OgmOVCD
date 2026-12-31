import argparse
import csv
import json
import os

def main() -> None:
    ap = argparse.ArgumentParser(description='Summarize validation-set SAM 3 confidence scan')
    ap.add_argument('--root', default='./result/val_conf_scan')
    ap.add_argument('--output', default=None)
    args = ap.parse_args()
    names = [f'{ds}_c{c}' for ds in ('LEVIR', 'WHU') for c in (20, 30, 40, 50, 60, 70)]
    rows = []
    for name in names:
        p = os.path.join(args.root, name, 'run_config.json')
        if not os.path.exists(p):
            continue
        with open(p, encoding='utf-8') as f:
            d = json.load(f)
        a = d.get('args', {})
        m = d.get('metrics', {})
        iou = m.get('IoU')
        rows.append({'name': name, 'dataset': 'LEVIR' if name.startswith('LEVIR') else 'WHU', 'mode': a.get('mode'), 'conf': a.get('confidence_threshold'), 'alpha': a.get('feature_weight'), 'beta': a.get('position_weight'), 'gamma': a.get('overlap_weight'), 'window_size': a.get('window_size'), 'window_stride': a.get('window_stride'), 'IoU': '' if iou is None else f'{float(iou):.4f}'})
    fields = ['name', 'dataset', 'mode', 'conf', 'alpha', 'beta', 'gamma', 'window_size', 'window_stride', 'IoU']
    output = args.output or os.path.join(args.root, 'summary.csv')
    os.makedirs(os.path.dirname(output) or '.', exist_ok=True)
    with open(output, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f'[写入] {output} ({len(rows)} rows)')
if __name__ == '__main__':
    main()
