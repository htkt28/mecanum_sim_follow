#!/usr/bin/env python3
"""100% Local YOLO11n Trainer & ONNX Exporter (Leak-Free 70/15/15 Train/Val/Test Split)."""

import argparse
import json
import os
import random
import shutil

import yaml


DEFAULT_CLASSES = ['hop_do', 'hop_vang', 'hop_xanh_la', 'hop_xanh_bien']


def _extract_prefix(fname: str, class_names: list[str]) -> str:
    """Group image filename by class prefix (hop_do, ..., hon_hop) for stratified splitting."""
    for p in list(class_names) + ['hon_hop']:
        if fname.startswith(f'{p}_'):
            return p
    return 'other'


def auto_build_yolo_split(
    raw_dir: str,
    split_dir: str,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> str:
    """Split raw/images + raw/labels into 70% train / 15% val / 15% test with zero leakage."""
    raw_img_dir = os.path.join(raw_dir, 'images')
    raw_lbl_dir = os.path.join(raw_dir, 'labels')
    cls_file = os.path.join(raw_dir, 'classes.txt')
    lock_file = os.path.join(raw_dir, '.locked_split_70_15_15.json')

    if not os.path.isdir(raw_img_dir):
        raise SystemExit(
            f'Khong tim thay thu muc anh: {raw_img_dir}\n'
            'Hay chay collect_dataset.launch.py de chup anh truoc!'
        )

    class_names = list(DEFAULT_CLASSES)
    if os.path.isfile(cls_file):
        with open(cls_file, 'r', encoding='utf-8') as f:
            loaded = [ln.strip() for ln in f if ln.strip()]
            if loaded:
                class_names = loaded

    valid_pairs: list[tuple[str, str]] = []
    for fname in sorted(os.listdir(raw_img_dir)):
        if not fname.lower().endswith(('.jpg', '.png')):
            continue
        stem = os.path.splitext(fname)[0]
        lpath = os.path.join(raw_lbl_dir, f'{stem}.txt')
        if os.path.isfile(lpath):
            valid_pairs.append((fname, f'{stem}.txt'))

    if len(valid_pairs) < 10:
        raise SystemExit(
            f'Chi tim thay {len(valid_pairs)} anh da co file nhan .txt trong {raw_lbl_dir}!\n'
            'Hay duyet/gan nhan bang local_yolo_labeler.py truoc khi train.'
        )

    locked_map: dict[str, str] = {}
    tr_r = round(1.0 - val_ratio - test_ratio, 4)
    ratio_tag = f'{tr_r}_{round(val_ratio, 4)}_{round(test_ratio, 4)}'
    if os.path.isfile(lock_file):
        try:
            with open(lock_file, 'r', encoding='utf-8') as f:
                saved = json.load(f)
            if isinstance(saved, dict) and saved.get('ratio_tag') == ratio_tag:
                raw_assign = saved.get('assignments', {})
                if isinstance(raw_assign, dict):
                    locked_map = {
                        str(k): str(v)
                        for k, v in raw_assign.items()
                        if v in ('train', 'val', 'test')
                    }
        except Exception:
            locked_map = {}

    buckets: dict[str, list[tuple[str, str]]] = {'train': [], 'val': [], 'test': []}
    new_by_prefix: dict[str, list[tuple[str, str]]] = {}

    for pair in valid_pairs:
        fname = pair[0]
        assigned = locked_map.get(fname)
        if assigned in buckets:
            buckets[assigned].append(pair)
        else:
            pref = _extract_prefix(fname, class_names)
            new_by_prefix.setdefault(pref, []).append(pair)

    for pref in sorted(new_by_prefix.keys()):
        grp = list(new_by_prefix[pref])
        rng = random.Random(f'42_{pref}_{len(locked_map)}')
        rng.shuffle(grp)
        n_grp = len(grp)
        n_val = int(round(n_grp * val_ratio))
        n_test = int(round(n_grp * test_ratio))
        if n_grp >= 6:
            n_val = max(1, n_val)
            n_test = max(1, n_test)
        if n_val + n_test >= n_grp:
            n_test = max(0, min(n_test, n_grp // 4))
            n_val = max(0, min(n_val, n_grp // 4))

        for idx_p, item in enumerate(grp):
            if idx_p < n_test:
                b_name = 'test'
            elif idx_p < n_test + n_val:
                b_name = 'val'
            else:
                b_name = 'train'
            buckets[b_name].append(item)
            locked_map[item[0]] = b_name

    if not buckets['val'] and len(buckets['train']) >= 3:
        moved = buckets['train'].pop()
        buckets['val'].append(moved)
        locked_map[moved[0]] = 'val'
    if not buckets['test'] and len(buckets['train']) >= 3:
        moved = buckets['train'].pop()
        buckets['test'].append(moved)
        locked_map[moved[0]] = 'test'

    try:
        with open(lock_file, 'w', encoding='utf-8') as f:
            json.dump(
                {'ratio_tag': ratio_tag, 'assignments': locked_map},
                f,
                indent=2,
                sort_keys=True,
            )
    except OSError:
        pass

    if os.path.isdir(split_dir):
        shutil.rmtree(split_dir)

    for sub in ('train', 'val', 'test'):
        subset = sorted(buckets[sub], key=lambda x: x[0])
        out_i = os.path.join(split_dir, 'images', sub)
        out_l = os.path.join(split_dir, 'labels', sub)
        os.makedirs(out_i, exist_ok=True)
        os.makedirs(out_l, exist_ok=True)
        for img_name, lbl_name in subset:
            shutil.copy2(os.path.join(raw_img_dir, img_name), os.path.join(out_i, img_name))
            shutil.copy2(os.path.join(raw_lbl_dir, lbl_name), os.path.join(out_l, lbl_name))

    yaml_path = os.path.join(split_dir, 'data.yaml')
    cfg = {
        'path': os.path.abspath(split_dir),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'names': dict(enumerate(class_names)),
    }
    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    n_tot = len(valid_pairs)
    n_tr, n_va, n_te = len(buckets['train']), len(buckets['val']), len(buckets['test'])
    print(
        f'[Auto-Split 70/15/15] Tong {n_tot} anh co nhan -> '
        f'Train: {n_tr} ({100.0 * n_tr / n_tot:.1f}%) | '
        f'Val: {n_va} ({100.0 * n_va / n_tot:.1f}%) | '
        f'Test: {n_te} ({100.0 * n_te / n_tot:.1f}%)'
    )
    return yaml_path


def detect_workspace_root(script_path: str = __file__) -> str:
    """Resolve enclosing ROS 2 workspace root from either src/ or install/ layout."""
    cur = os.path.dirname(os.path.abspath(script_path))
    for _ in range(6):
        if os.path.isdir(os.path.join(cur, 'src', 'mecanum_description')):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return os.path.expanduser('~/mecanum_box_follower_ws')


def main() -> None:
    """Train custom YOLO11n locally, evaluate on independent Test set, and export ONNX."""
    ws_root = detect_workspace_root(__file__)
    parser = argparse.ArgumentParser(
        description='Local YOLO11n Trainer (70/15/15 Split) & ONNX Exporter for Mecanum Robot'
    )
    parser.add_argument(
        '--data',
        default='',
        help='Optional path to data.yaml (if omitted, auto-splits custom_yolo_dataset/raw)',
    )
    parser.add_argument(
        '--raw-dir',
        default=os.path.join(ws_root, 'custom_yolo_dataset', 'raw'),
        help='Raw dataset folder collected by astra_dataset_collector.py',
    )
    default_ckpt = os.path.join(ws_root, 'yolo11n.pt')
    if not os.path.isfile(default_ckpt):
        default_ckpt = 'yolo11n.pt'
    parser.add_argument(
        '--model',
        default=default_ckpt,
        help='Base YOLO checkpoint (e.g. yolo11n.pt or previous leak-free best.pt)',
    )
    parser.add_argument('--epochs', type=int, default=50, help='Training epochs (default: 50)')
    parser.add_argument(
        '--imgsz', type=int, default=640, help='Training image size (default: 640)'
    )
    parser.add_argument('--batch', type=int, default=8, help='Batch size (default: 8)')
    parser.add_argument(
        '--val-ratio', type=float, default=0.15, help='Validation ratio (default: 0.15)'
    )
    parser.add_argument(
        '--test-ratio', type=float, default=0.15, help='Independent Test ratio (default: 0.15)'
    )
    parser.add_argument(
        '--freeze',
        type=int,
        default=10,
        help='Freeze first N backbone layers for 2.5x faster transfer learning (default: 10)',
    )
    parser.add_argument(
        '--run-name',
        default='mecanum_4colors',
        help='Subfolder name under custom_yolo_dataset/runs/ (default: mecanum_4colors)',
    )
    parser.add_argument(
        '--out-dir',
        default=os.path.join(ws_root, 'src', 'mecanum_description', 'models'),
        help='Output folder for custom_objects.onnx and custom_classes.txt',
    )
    parser.add_argument(
        '--split-only',
        action='store_true',
        help='Only build/update the 70/15/15 yolo_split folder and exit without training',
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume interrupted training from runs/<run-name>/weights/last.pt',
    )
    args = parser.parse_args()

    dataset_root = os.path.dirname(os.path.abspath(os.path.expanduser(args.raw_dir)).rstrip('/'))
    split_dir = os.path.join(dataset_root, 'yolo_split')

    if args.split_only:
        yaml_out = auto_build_yolo_split(
            os.path.expanduser(args.raw_dir),
            split_dir,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
        )
        print(f'[HOAN TAT SPLIT 70/15/15] -> {yaml_out}')
        return

    from ultralytics import YOLO

    run_root = os.path.join(dataset_root, 'runs')
    last_ckpt = os.path.join(run_root, args.run_name, 'weights', 'last.pt')

    if args.resume:
        if not os.path.isfile(last_ckpt):
            raise SystemExit(f'Khong tim thay file last.pt de resume tai: {last_ckpt}')
        data_yaml = os.path.join(split_dir, 'data.yaml')
        with open(data_yaml, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
        names = cfg.get('names', [])
        class_list = (
            [names[k] for k in sorted(names.keys())]
            if isinstance(names, dict)
            else [str(x) for x in names]
        )
        print(f'=== TIEP TUC HUAN LUYEN TU CHECKPOINT: {last_ckpt} ===')
        model = YOLO(last_ckpt)
        results = model.train(resume=True)
    else:
        if args.data:
            data_yaml = os.path.expanduser(args.data)
        else:
            data_yaml = auto_build_yolo_split(
                os.path.expanduser(args.raw_dir),
                split_dir,
                val_ratio=args.val_ratio,
                test_ratio=args.test_ratio,
            )

        with open(data_yaml, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)

        names = cfg.get('names', [])
        if isinstance(names, dict):
            class_list = [names[k] for k in sorted(names.keys())]
        else:
            class_list = [str(x) for x in names]

        print(f'=== BẮT ĐẦU HUẤN LUYỆN LOCAL ({args.model}) CHO CÁC LỚP: {class_list} ===')
        model = YOLO(args.model)
        results = model.train(
            data=data_yaml,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            freeze=args.freeze,
            workers=4,
            project=run_root,
            name=args.run_name,
            exist_ok=True,
        )

    best_pt = os.path.join(str(results.save_dir), 'weights', 'best.pt')
    best_model = YOLO(best_pt)

    if cfg.get('test'):
        print('=== ĐÁNH GIÁ ĐỘC LẬP TRÊN TẬP HOLD-OUT TEST (15%) ===')
        test_metrics = best_model.val(
            data=data_yaml,
            split='test',
            imgsz=args.imgsz,
            batch=args.batch,
            project=run_root,
            name=f'{args.run_name}_test',
            exist_ok=True,
        )
        box_m = getattr(test_metrics, 'box', None)
        if box_m is not None:
            print(
                f'[KẾT QUẢ TẬP TEST ĐỘC LẬP] '
                f'Precision={float(box_m.mp):.4f} | '
                f'Recall={float(box_m.mr):.4f} | '
                f'mAP@0.5={float(box_m.map50):.4f} | '
                f'mAP@0.5:0.95={float(box_m.map):.4f}'
            )

    exported_onnx = best_model.export(format='onnx', imgsz=[480, 640], simplify=False)

    out_dir = os.path.expanduser(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    target_onnx = os.path.join(out_dir, 'custom_objects.onnx')
    target_txt = os.path.join(out_dir, 'custom_classes.txt')

    shutil.copy2(str(exported_onnx), target_onnx)
    with open(target_txt, 'w', encoding='utf-8') as f:
        for cname in class_list:
            f.write(f'{cname}\n')

    install_models = os.path.join(
        ws_root, 'install', 'mecanum_description', 'share', 'mecanum_description', 'models'
    )
    if os.path.isdir(install_models):
        shutil.copy2(target_onnx, os.path.join(install_models, 'custom_objects.onnx'))
        shutil.copy2(target_txt, os.path.join(install_models, 'custom_classes.txt'))

    print('=================================================================')
    print(f'[HOÀN TẤT] Đã xuất mô hình Local ONNX -> {target_onnx}')
    print(f'[HOÀN TẤT] Đã lưu danh sách 4 nhãn   -> {target_txt}')
    print(f'[HOÀN TẤT] Checkpoint tốt nhất       -> {best_pt}')
    print('=================================================================')


if __name__ == '__main__':
    main()
