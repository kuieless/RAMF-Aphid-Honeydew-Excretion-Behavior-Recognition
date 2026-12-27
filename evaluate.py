"""Run RT-DETR-RK50-2 on YOLO images and compute AP at IoU 0.50."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.utils.metrics import ap_per_class, box_iou
from ultralytics.utils.ops import xywh2xyxy

from rk50 import load_model

SIZE = 640


def match(pred, labels):
    """Original Ultralytics 8.0.201 greedy, class-aware matching at IoU 0.5."""
    hits = np.zeros((len(pred), 1), dtype=bool)
    iou = box_iou(xywh2xyxy(labels[:, 1:]), pred[:, :4])
    iou *= labels[:, :1] == pred[:, 5]
    iou = iou.numpy()
    pairs = np.argwhere(iou >= 0.5)
    if len(pairs):
        pairs = pairs[iou[tuple(pairs.T)].argsort()[::-1]]
        # Keep the highest IoU per prediction, then the highest score per label.
        pairs = pairs[np.unique(pairs[:, 1], return_index=True)[1]]
        pairs = pairs[np.unique(pairs[:, 0], return_index=True)[1]]
        hits[pairs[:, 1]] = True
    return hits


def read_labels(path):
    if not path.exists() or not path.read_text().strip():
        return torch.empty((0, 5))
    labels = np.loadtxt(path, dtype=np.float32, ndmin=2)
    if labels.shape[1] != 5 or not np.isfinite(labels).all() or (labels < 0).any() or (labels[:, 1:] > 1).any():
        raise ValueError(f"Invalid YOLO labels: {path}")
    return torch.from_numpy(labels)


def predict(model, images, device):
    batch = np.stack([cv2.resize(im, (SIZE, SIZE)) for im in images])
    x = torch.from_numpy(batch[:, :, :, ::-1].copy()).permute(0, 3, 1, 2)
    outputs = model(x.to(device).float().div_(255))[0].cpu()
    for row in outputs:
        score, category = row[:, 4:].max(-1)
        boxes = xywh2xyxy(row[:, :4] * SIZE)
        pred = torch.cat((boxes, score[:, None], category[:, None]), dim=1)
        yield pred[score.argsort(descending=True)]


@torch.inference_mode()
def detect_image(args):
    image = cv2.imread(str(args.image))
    if image is None:
        raise SystemExit(f"Cannot read {args.image}")
    model = load_model(args.weights, args.device)
    pred = next(predict(model, [image], args.device))
    h, w = image.shape[:2]
    pred[:, :4] *= torch.tensor([w, h, w, h]) / SIZE
    for x1, y1, x2, y2, score, cls in pred[pred[:, 4] >= args.conf].tolist():
        tag = f"{model.names[int(cls)]} {score:.3f}"
        print(tag, [round(x, 1) for x in (x1, y1, x2, y2)])
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 210, 255), 2)
        cv2.putText(image, tag, (int(x1), max(18, int(y1)-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 210, 255), 2)
    if args.output.resolve() == args.image.resolve():
        raise SystemExit("Choose a separate output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), image):
        raise OSError(f"Cannot write {args.output}")
    print(f"Saved {args.output}")


@torch.inference_mode()
def evaluate(args):
    folder = args.data / "images" / args.split
    labels = args.data / "labels" / args.split
    paths = sorted(p for p in folder.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not paths or not labels.is_dir():
        raise SystemExit(f"Expected images in {folder} and YOLO labels in {labels}")
    if args.batch < 1:
        raise SystemExit("--batch must be positive")
    model = load_model(args.weights, args.device)
    print(f"{args.split}: {len(paths)} images, device={args.device}, classes={model.names}", flush=True)
    stats = []
    for start in range(0, len(paths), args.batch):
        group = paths[start:start + args.batch]
        images = [cv2.imread(str(p)) for p in group]
        for path, im in zip(group, images):
            if im is None:
                raise ValueError(f"Cannot read {path}")
        for path, im, pred in zip(group, images, predict(model, images, args.device)):
            target = read_labels(labels / (path.stem + ".txt"))
            h, w = im.shape[:2]
            scale = torch.tensor([w, h, w, h])
            pred[:, :4] *= scale / SIZE
            target[:, 1:] *= scale
            stats.append((match(pred, target), pred[:, 4].numpy(), pred[:, 5].numpy(), target[:, 0].numpy()))
        if start % (10 * args.batch) == 0:
            print(f"{len(stats)}/{len(paths)}", flush=True)

    tp, conf, cls, truth = (np.concatenate(items) for items in zip(*stats))
    if not len(truth):
        raise SystemExit(f"No ground truth in {labels}")
    result = ap_per_class(tp, conf, cls, truth)
    ap, ids = result[5][:, 0], result[6]
    for i, value in zip(ids, ap):
        print(f"{model.names[i]} ({int((truth == i).sum())} labels): AP50={value:.6f}")
    print(f"mAP50={ap.mean():.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("kan.pt"))
    parser.add_argument("--data", type=Path, default=Path("10-video-yolo2-milu2"))
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--image", type=Path, help="Run one image instead of scoring a split")
    parser.add_argument("--output", type=Path, default=Path("runs/prediction.jpg"))
    parser.add_argument("--conf", type=float, default=0.25, help="Display threshold for --image only")
    args = parser.parse_args()
    if args.image:
        detect_image(args)
    else:
        evaluate(args)
