
#!/usr/bin/env python
"""
Training / evaluation for Point Transformer V3 (random init) + ECT-gated attention (ptv3_ect.py).

The data / ECS arguments are the same as in the DGCNN main (main_edge.py), and the datasets are
built by the very same ``get_dataset(...)`` call, so both projects share one data pipeline:

    --task cls : object classification  (modelnet40 / shapenet / donut_genus / donut_components)
    --task seg : part segmentation      (shapenetpart)

Pipeline per batch
  dataset -> (B, N, 3) clouds + (B, N) or (B, N, L) ECT scores -> ptv3.prepare (grid sampling)
          -> ECT scores averaged per kept grid cell -> ptv3.collate -> backbone -> head -> loss

Examples
    python main.py --dataset modelnet40 --use_gate False                      # plain PTv3 baseline
    python main.py --dataset modelnet40                                       # ECT-gated PTv3
    python main.py --dataset donut_components --donut_fraction 0.1 --gate_mode channel
    python main.py --dataset donut_genus --scales 1 2 --scale_mode mix
"""

from __future__ import print_function

import argparse
import math
import os
import random
import shutil
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

import point_transformer_v3 as ptv3
from data_pyg import NUM_CLASSES, get_dataset
from ptv3_models import build_model, gate_info

SEG_NUM_PARTS = 50


def str2bool(v):
    # argparse's type=bool treats ANY non-empty string (incl. "False") as True
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    if v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


class IOStream:
    def __init__(self, path):
        self.f = open(path, 'a')

    def cprint(self, text):
        print(text)
        self.f.write(text + '\n')
        self.f.flush()


def _init_(args):
    base = 'checkpoints/' + args.exp_name
    os.makedirs(base + '/models', exist_ok=True)
    for f in [os.path.basename(__file__), 'ptv3_models.py', 'ptv3_ect.py', 'ptv3_custom.py', 'scale_reduce.py', 'data_pyg.py']:
        if os.path.exists(f):
            shutil.copy(f, base + '/' + f + '.backup')


# --------------------------------------------------------------------------- model
def make_model(args, device):
    """Thin wrapper: the model itself is defined in ptv3_models.py."""
    return build_model(args.task, args.num_classes, device, precision=args.precision,
                       patch_size=args.patch_size, drop_path=args.drop_path,
                       use_gate=args.use_gate, gate_mode=args.gate_mode,
                       num_scales=len(args.scales), scale_mode=args.scale_mode)


def get_gate_info(args, model):
    """Gate diagnostics to log, or None if the model is ungated."""
    return gate_info(model) if args.use_gate else None


def format_gate(info):
    if info is None:
        return ''
    return ' '.join(f"{k}=" + ('[' + ','.join('%.3f' % a for a in v) + ']' if isinstance(v, list)
                               else '%.4f' % v) for k, v in info.items())


# --------------------------------------------------------------------------- data
def unpack_batch(args, batch):
    """Dataset item -> (clouds (B,N,3), labels, ect (B,N) or (B,N,L)); same tuples as main_edge.py."""
    if args.task == 'seg':
        clouds, ect, _category, part_labels = batch  # part_labels: (B, N)
        return clouds, part_labels.long(), ect
    clouds, ect, label = batch
    return clouds, label.view(-1), ect  # label: (B, 1) -> (B,)


def make_point(clouds, ect, device, grid_size):
    """Grid-sample every cloud (PTv3 needs one point per cell) and pack them into one batch.

    If `ect` is given, the per-point scores are averaged over the points of each kept grid cell
    and stored as point["ect"] (rows aligned with feat), where the gated blocks read them.

    Returns the packed Point and, per sample, `inverse` (N,): the kept row of each original
    point, used to bring per-row predictions back to all N input points.
    """
    clouds = clouds.to(device, non_blocking=True)
    items = [
        ptv3.prepare(c, feat=('coord',), center=False, grid_size=grid_size, pick='random',
                     device=device)
        for c in clouds
    ]
    point = ptv3.collate([p for p, _ in items])
    if ect is not None:
        ect = ect.to(device, non_blocking=True).float()
        if ect.dim() == 2:                       # (B, N) -> (B, N, 1)
            ect = ect.unsqueeze(-1)
        rows = []
        for (p, inv), e in zip(items, ect):
            k = p['feat'].shape[0]
            s = e.new_zeros(k, e.shape[1]).index_add_(0, inv, e)
            cnt = torch.bincount(inv, minlength=k).clamp(min=1).unsqueeze(1).to(e.dtype)
            rows.append(s / cnt)
        point['ect'] = torch.cat(rows)           # (sum kept rows, L)
    return point, [inv for _, inv in items]


def seg_logits_per_point(logits, point, inverses):
    """(sum kept rows, C) -> (B*N, C): every original point takes the logits of its cell."""
    ends = point['offset'].tolist()
    parts, start = [], 0
    for end, inv in zip(ends, inverses):
        parts.append(logits[start:end][inv])
        start = end
    return torch.cat(parts)


def make_loaders(args, device):
    """Same get_dataset(...) call (and argument order) as main_edge.py."""
    train_set = get_dataset(args.dataset, 'train', args.num_points, args.complexity_method,
                            args.donut_fraction, args.num_thetas,
                            num_steps=args.num_steps, scales=tuple(args.scales))
    test_set = get_dataset(args.dataset, 'test', args.num_points, args.complexity_method,
                           args.donut_fraction, args.num_thetas,
                           num_steps=args.num_steps, scales=tuple(args.scales))
    kw = dict(num_workers=args.num_workers, pin_memory=device.type == 'cuda',
              persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              drop_last=True, **kw)
    test_loader = DataLoader(test_set, batch_size=args.test_batch_size, shuffle=False,
                             drop_last=False, **kw)
    return train_loader, test_loader


# --------------------------------------------------------------------------- train / eval
def run_epoch(args, model, loader, device, optimizer=None, scheduler=None, scaler=None, desc=''):
    train = optimizer is not None
    model.train(train)
    nc = args.num_classes
    loss_sum, n_seen, n_correct = 0.0, 0, 0
    confusion = torch.zeros(nc, nc, dtype=torch.long) if args.task == 'seg' else None

    bar = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
    for batch in bar:
        clouds, labels, ect = unpack_batch(args, batch)
        labels = labels.to(device, non_blocking=True)
        point, inverses = make_point(clouds, ect if args.use_gate else None, device,
                                     args.grid_size)

        with torch.set_grad_enabled(train):
            out = model(point)
            if args.task == 'seg':
                out = seg_logits_per_point(out, point, inverses)
                labels = labels.reshape(-1)
            loss = F.cross_entropy(out, labels,
                                   label_smoothing=args.label_smoothing if train else 0.0)

        if train:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        pred = out.argmax(1)
        loss_sum += loss.item() * labels.numel()
        n_seen += labels.numel()
        n_correct += (pred == labels).sum().item()
        postfix = dict(loss=f'{loss_sum / n_seen:.4f}', acc=f'{n_correct / n_seen:.4f}')
        if train:
            postfix['lr'] = f'{optimizer.param_groups[0]["lr"]:.6f}'
            info = get_gate_info(args, model)
            if info is not None:
                postfix['gate'] = format_gate({k: v for k, v in info.items() if k == 'lambda'})
        bar.set_postfix(**postfix)
        if confusion is not None:
            idx = labels * nc + pred
            confusion += torch.bincount(idx, minlength=nc ** 2).view(nc, -1).cpu()

    stats = {'loss': loss_sum / max(n_seen, 1), 'acc': n_correct / max(n_seen, 1)}
    if confusion is not None:
        tp = confusion.diag().float()
        union = confusion.sum(0) + confusion.sum(1) - confusion.diag()
        present = union > 0
        stats['miou'] = (tp[present] / union[present]).mean().item()
    stats['score'] = stats['miou'] if args.task == 'seg' else stats['acc']
    return stats


def fmt(tag, epoch, s, task, gate=None):
    out = '%s %d, loss: %.6f, %s acc: %.6f' % (tag, epoch, s['loss'], tag.lower(), s['acc'])
    if task == 'seg':
        out += ', %s mIoU: %.6f' % (tag.lower(), s['miou'])
    if gate is not None:
        out += ', gate: ' + format_gate(gate)
    return out


def cosine_with_warmup(optimizer, total_steps, warmup_steps):
    def fn(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * t))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


def train(args, io):
    device = torch.device('cuda' if args.cuda else 'cpu')
    if device.type != 'cuda':
        io.cprint("WARNING: PTv3's fast kernels are Triton/CUDA; expect it to be slow or fail on CPU.")
    train_loader, test_loader = make_loaders(args, device)

    model = make_model(args, device)
    io.cprint('precision: %s' % model.backbone.precision)
    io.cprint('parameters: %.2f M' % (sum(p.numel() for p in model.parameters()) / 1e6))
    scaler = torch.amp.GradScaler('cuda', enabled=model.backbone.precision == 'fp16')

    # no weight decay on biases / norm parameters / gate lambdas & scale logits (ndim <= 1)
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim <= 1 else decay).append(p)
    optimizer = torch.optim.AdamW(
        [{'params': decay, 'weight_decay': args.weight_decay},
         {'params': no_decay, 'weight_decay': 0.0}], lr=args.lr)
    steps = len(train_loader)
    scheduler = cosine_with_warmup(optimizer, args.epochs * steps, args.warmup_epochs * steps)

    start_epoch, best = 0, 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch, best = ckpt['epoch'] + 1, ckpt['best']
        io.cprint('resumed from %s at epoch %d' % (args.resume, start_epoch))

    base = 'checkpoints/' + args.exp_name
    key = 'miou' if args.task == 'seg' else 'acc'
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        tr = run_epoch(args, model, train_loader, device, optimizer, scheduler, scaler,
                       desc=f'Epoch {epoch}/{args.epochs} [Train]')
        io.cprint(fmt('Train', epoch, tr, args.task, get_gate_info(args, model)))
        te = run_epoch(args, model, test_loader, device, desc=f'Epoch {epoch}/{args.epochs} [Test]')
        io.cprint(fmt('Test', epoch, te, args.task) + '  (%.0fs)' % (time.time() - t0))

        if te['score'] >= best:
            best = te['score']
            torch.save(model.state_dict(), base + '/models/model.t7')
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(), 'epoch': epoch, 'best': best},
                   base + '/models/last.pt')
    io.cprint('best test %s: %.6f' % (key, best))


def test(args, io):
    device = torch.device('cuda' if args.cuda else 'cpu')
    _, test_loader = make_loaders(args, device)
    model = make_model(args, device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    stats = run_epoch(args, model, test_loader, device, desc='Testing')
    io.cprint(fmt('Test', 0, stats, args.task, get_gate_info(args, model)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Point Transformer V3 + ECT gate: recognition / segmentation')
    parser.add_argument('--exp_name', type=str, default='exp', metavar='N',
                        help='Name of the experiment')
    parser.add_argument('--task', type=str, default='cls', choices=['cls', 'seg'],
                        help='cls = object classification, seg = part segmentation')
    parser.add_argument('--dataset', type=str, default='modelnet40', metavar='N',
                        choices=['modelnet40', 'shapenet', 'shapenetpart',
                                 'donut_genus', 'donut_components'],
                        help='modelnet40 / shapenet (16-category classification) / '
                             'donut_genus / donut_components (DONUT topology classification) '
                             'for --task cls; shapenetpart for --task seg')
    parser.add_argument('--donut_fraction', type=float, default=1.0,
                        help='DONUT only: fraction (0, 1] of the train and test shards to '
                             'download/use. Use e.g. 0.1 for a quick debug run (~5 GB) and 1.0 '
                             'for the full dataset; raising it later downloads only the extra shards.')
    parser.add_argument('--batch_size', type=int, default=32, metavar='batch_size',
                        help='Size of batch)')
    parser.add_argument('--test_batch_size', type=int, default=16, metavar='batch_size',
                        help='Size of batch)')
    parser.add_argument('--epochs', type=int, default=100, metavar='N',
                        help='number of episode to train ')
    parser.add_argument('--lr', type=float, default=1e-3, metavar='LR',
                        help='peak learning rate (AdamW, cosine schedule with warmup)')
    parser.add_argument('--no_cuda', type=str2bool, default=False,
                        help='enables CUDA training')
    parser.add_argument('--seed', type=int, default=1, metavar='S',
                        help='random seed (default: 1)')
    parser.add_argument('--eval', type=str2bool, default=False,
                        help='evaluate the model')
    parser.add_argument('--num_points', type=int, default=1024,
                        help='num of points to use')
    parser.add_argument('--model_path', type=str, default='', metavar='N',
                        help='Pretrained model path')
    parser.add_argument('--resume', type=str, default=None,
                        help='path to a last.pt checkpoint to resume training from')

    # --- ECT complexity gating options (same names / defaults as main_edge.py) ---
    parser.add_argument('--use_gate', type=str2bool, default=True,
                        help='inject the ECT complexity score into PTv3 via the attention gate '
                             '(set False to run the plain PTv3 baseline for comparison)')
    parser.add_argument('--complexity_method', type=str, default='entropy',
                        choices=['variance_auc', 'l2_norm', 'max_variance', 'entropy', 'combined_mean'],
                        help='how the ECT is reduced to a per-point complexity score in [0, 1]')
    parser.add_argument('--num_thetas', type=int, default=64, metavar='N',
                        help='number of ECT directions (thetas) used when computing the complexity score')
    parser.add_argument('--num_steps', type=int, default=None, metavar='N',
                        help='number of ECT thresholds (default: same as --num_thetas)')
    # --- multi-scale ECS ---
    parser.add_argument('--scales', type=int, nargs='+', default=[1],
                        help='hop radii of the ECS patches, e.g. "--scales 1 2"')
    parser.add_argument('--scale_mode', type=str, default='single', choices=['single', 'mix', 'diff'],
                        help="how the per-scale scores are reduced to one gate score: first scale, "
                             "learned convex mix, or cross-scale difference")

    # --- PTv3-specific options ---
    parser.add_argument('--gate_mode', type=str, default='lambda', choices=['lambda', 'channel'],
                        help='lambda: attn * (1 + lambda * g) (same form as the DGCNN gate). '
                             'channel: attn * (1 + lambda * MLP(g)), zero-initialised MLP')
    parser.add_argument('--grid_size', type=float, default=0.02,
                        help='grid cell (clouds are unit-normalised, ~[-1, 1]); smaller = more points kept')
    parser.add_argument('--patch_size', type=int, default=1024)
    parser.add_argument('--drop_path', type=float, default=0.1)
    parser.add_argument('--precision', type=str, default='auto',
                        choices=['auto', 'fp32', 'fp16', 'bf16'])
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--warmup_epochs', type=int, default=3)
    parser.add_argument('--label_smoothing', type=float, default=0.1)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--num_workers', type=int, default=8)

    args = parser.parse_args()

    # task <-> dataset consistency (as in main_edge.py)
    if args.scale_mode == 'mix' and len(args.scales) < 2:
        parser.error("--scale_mode mix needs at least two --scales")
    if args.scale_mode == 'diff' and len(args.scales) != 2:
        parser.error("--scale_mode diff needs exactly two --scales")
    if args.task == 'seg' and args.dataset != 'shapenetpart':
        parser.error("--task seg requires --dataset shapenetpart")
    if args.task == 'cls' and args.dataset == 'shapenetpart':
        parser.error("--dataset shapenetpart is only for --task seg")
    args.num_classes = SEG_NUM_PARTS if args.task == 'seg' else NUM_CLASSES[args.dataset]

    _init_(args)

    io = IOStream('checkpoints/' + args.exp_name + '/run.log')
    io.cprint(str(args))

    args.cuda = not args.no_cuda and torch.cuda.is_available()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.cuda:
        io.cprint('Using GPU : ' + str(torch.cuda.current_device()) + ' from '
                  + str(torch.cuda.device_count()) + ' devices')
        torch.cuda.manual_seed(args.seed)
    else:
        io.cprint('Using CPU')

    if not args.eval:
        train(args, io)
    else:
        test(args, io)
