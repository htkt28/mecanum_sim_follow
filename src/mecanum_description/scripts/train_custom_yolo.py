#!/usr/bin/env python3
"""100% Local YOLO11n Trainer & ONNX Exporter (Auto train/val split + Transfer Learning)."""

import argparse
import os
import random
import shutil

import yaml


DEFAULT_CLASSES = ['hop_do', 'hop_vang', 'hop_xanh_la', 'hop_xanh_bien']


def _infer_sample_group(img_name: str, class_names: list[str]) -> str:
    """Group chronologically named frames by prefix so every color class is stratified."""
    for cname in class_names:
        if img_name.startswith(f'{cname}_'):
            return cname
    if img_name.startswith('hon_hop_'):
        return 'hon_hop'
    return img_name.split('_', 1)[0]


def stratified_temporal_split(
    valid_pairs: list[tuple[str, str]],
    class_names: list[str],
    val_ratio: float = 0.15,
    test_ratio: float = 0.0,
    block_size: int = 10,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    """Split pairs by contiguous temporal blocks per class to prevent frame-to-frame leakage."""
    groups: dict[str, list[tuple[str, str]]] = {}
    for pair in sorted(valid_pairs, key=lambda kv: kv[0]):
        grp = _infer_sample_group(pair[0], class_names)
        groups.setdefault(grp, []).append(pair)

    rng = random.Random(42)
    train_set: list[tuple[str, str]] = []
    val_set: list[tuple[str, str]] = []
    test_set: list[tuple[str, str]] = []
    bsize = max(1, int(block_size))

    for _grp, items in sorted(groups.items()):
        n = len(items)
        if n < bsize * 3:
            n_test = int(round(n * test_ratio)) if test_ratio > 0.0 and n >= 4 else 0
            n_val = max(1, int(round(n * val_ratio))) if n >= 2 else 0
            n_train = max(1, n - n_val - n_test)
            n_val = max(0, min(n_val, n - n_train))
            n_test = max(0, n - n_train - n_val)
            train_set.extend(items[:n_train])
            val_set.extend(items[n_train:n_train + n_val])
            test_set.extend(items[n_train + n_val:n_train + n_val + n_test])
            continue

        blocks = [items[i:i + bsize] for i in range(0, n, bsize)]
        rng.shuffle(blocks)
        nb = len(blocks)
        nb_test = max(1, int(round(nb * test_ratio))) if test_ratio > 0.0 else 0
        nb_val = max(1, int(round(nb * val_ratio)))
        if nb_val + nb_test >= nb:
            nb_test = max(0, nb - nb_val - 1)
        for b in blocks[:nb_val]:
            val_set.extend(b)
        for b in blocks[nb_val:nb_val + nb_test]:
            test_set.extend(b)
        for b in blocks[nb_val + nb_test:]:
            train_set.extend(b)

    if len(val_set) < 2 and len(train_set) > 2:
        needed = 2 - len(val_set)
        val_set.extend(train_set[-needed:])
        train_set = train_set[:-needed]

    return train_set, val_set, test_set


def auto_build_yolo_split(
    raw_dir: str,
    split_dir: str,
    val_ratio: float = 0.15,
    test_ratio: float = 0.0,
) -> str:
    """Split raw/images + raw/labels into train/, val/ (and optional test/) without leakage."""
    raw_img_dir = os.path.join(raw_dir, 'images')
    raw_lbl_dir = os.path.join(raw_dir, 'labels')
    cls_file = os.path.join(raw_dir, 'classes.txt')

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

    valid_pairs = []
    for fname in sorted(os.listdir(raw_img_dir)):
        if not fname.lower().endswith(('.jpg', '.png')):
            continue
        stem = os.path.splitext(fname)[0]
        lpath = os.path.join(raw_lbl_dir, f'{stem}.txt')
        if os.path.isfile(lpath):
            valid_pairs.append((fname, f'{stem}.txt'))

    if len(valid_pairs) < 8:
        raise SystemExit(
            f'Chi tim thay {len(valid_pairs)} anh da co file nhan .txt trong {raw_lbl_dir}!\n'
            'Hay duyet/gan nhan bang local_yolo_labeler.py truoc khi train.'
        )

    train_set, val_set, test_set = stratified_temporal_split(
        valid_pairs, class_names, val_ratio=val_ratio, test_ratio=test_ratio
    )

    if os.path.isdir(split_dir):
        shutil.rmtree(split_dir)

    splits_to_write = [('train', train_set), ('val', val_set)]
    if test_set:
        splits_to_write.append(('test', test_set))

    for sub, subset in splits_to_write:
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
    }
    if test_set:
        cfg['test'] = 'images/test'
    cfg['names'] = dict(enumerate(class_names))
    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    test_str = f' | Test: {len(test_set)}' if test_set else ''
    print(
        f'[Auto-Split Temporal-Block] Tong {len(valid_pairs)} anh co nhan -> '
        f'Train: {len(train_set)} | Val: {len(val_set)}{test_str}'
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
    """Train custom YOLO11n locally on Laptop and export custom_objects.onnx."""
    ws_root = detect_workspace_root(__file__)
    parser = argparse.ArgumentParser(
        description='Local YOLO11n Trainer & ONNX Exporter for Mecanum Robot'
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
        help='Base YOLO checkpoint (e.g. yolo11n.pt, yolov8n.pt, yolo11s.pt)',
    )
    parser.add_argument('--epochs', type=int, default=50, help='Training epochs (default: 50)')
    parser.add_argument(
        '--imgsz', type=int, default=640, help='Training image size (default: 640)'
    )
    parser.add_argument('--batch', type=int, default=8, help='Batch size (default: 8)')
    parser.add_argument(
        '--test-ratio',
        type=float,
        default=0.0,
        help='Optional hold-out test split ratio (e.g. 0.10 for independent test evaluation)',
    )
    parser.add_argument(
        '--freeze',
        type=int,
        default=10,
        help='Freeze first N backbone layers for 2.5x faster CPU transfer learning (default: 10)',
    )
    parser.add_argument(
        '--out-dir',
        default=os.path.join(ws_root, 'src', 'mecanum_description', 'models'),
        help='Output folder for custom_objects.onnx and custom_classes.txt',
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume interrupted training from runs/mecanum_4colors/weights/last.pt',
    )
    args = parser.parse_args()

    from ultralytics import YOLO

    dataset_root = os.path.dirname(os.path.abspath(os.path.expanduser(args.raw_dir)).rstrip('/'))
    run_root = os.path.join(dataset_root, 'runs')
    last_ckpt = os.path.join(run_root, 'mecanum_4colors', 'weights', 'last.pt')

    if args.resume:
        if not os.path.isfile(last_ckpt):
            raise SystemExit(f'Khong tim thay file last.pt de resume tai: {last_ckpt}')
        split_yaml = os.path.join(dataset_root, 'yolo_split', 'data.yaml')
        with open(split_yaml, 'r', encoding='utf-8') as f:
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
            split_dir = os.path.join(dataset_root, 'yolo_split')
            data_yaml = auto_build_yolo_split(
                os.path.expanduser(args.raw_dir),
                split_dir,
                test_ratio=max(0.0, min(0.30, float(args.test_ratio))),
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
            name='mecanum_4colors',
            exist_ok=True,
        )

    best_pt = os.path.join(str(results.save_dir), 'weights', 'best.pt')
    best_model = YOLO(best_pt)
    exported_onnx = best_model.export(format='onnx', imgsz=[480, 640], simplify=False)

    out_dir = os.path.expanduser(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    target_onnx = os.path.join(out_dir, 'custom_objects.onnx')
    target_txt = os.path.join(out_dir, 'custom_classes.txt')

    shutil.copy2(str(exported_onnx), target_onnx)
    with open(target_txt, 'w', encoding='utf-8') as f:
        for cname in class_list:
            f.write(f'{cname}\n')

    # Đồng bộ thẳng sang thư mục install nếu đã build trước đó để chạy ngay không cần build lại
    install_models = os.path.join(
        ws_root, 'install', 'mecanum_description', 'share', 'mecanum_description', 'models'
    )
    if os.path.isdir(install_models):
        shutil.copy2(target_onnx, os.path.join(install_models, 'custom_objects.onnx'))
        shutil.copy2(target_txt, os.path.join(install_models, 'custom_classes.txt'))

    print('=================================================================')
    print(f'[HOÀN TẤT] Đã xuất mô hình Local ONNX -> {target_onnx}')
    print(f'[HOÀN TẤT] Đã lưu danh sách 4 nhãn   -> {target_txt}')
    print('Chạy ngay lệnh kiểm tra nhận diện:')
    print('  ros2 launch mecanum_description custom_object_follower.launch.py camera_mode:=astra')
    print('=================================================================')


if __name__ == '__main__':
    main()
