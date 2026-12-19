import argparse
import logging
import os
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from tensorboardX import SummaryWriter
from torch.autograd import Variable

from lib.pvt import RAPIRNet
from utils.dataloader import get_loader, test_dataset
from utils.reflection import (
    apply_gpu_reflection,
    derive_reflection_dir,
    list_reflection_files,
    parse_range,
)
from utils.utils import AvgMeter, adjust_lr, clip_gradient
EVAL_DATASETS = ['CAMO', 'COD10K', 'CHAMELEON', 'NC4K']
BEST_RULE_DATASETS = ['CAMO', 'COD10K', 'NC4K']
BEST_THRESHOLDS = {
    'CAMO': 0.068,
    'COD10K': 0.027,
    'NC4K': 0.044,
}


def load_matched_state_dict(model, state_dict, print_stats=True):
    """Load only matched key/shape weights."""
    num_matched, num_total = 0, 0
    curr_state_dict = model.state_dict()
    for key in curr_state_dict.keys():
        num_total += 1
        if key in state_dict and curr_state_dict[key].shape == state_dict[key].shape:
            curr_state_dict[key] = state_dict[key]
            num_matched += 1
    model.load_state_dict(curr_state_dict)
    if print_stats:
        print(f'Loaded state_dict: {num_matched}/{num_total} matched')


def structure_loss(pred, mask):
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)

    return (wbce + wiou).mean()


def _eval_dataset_mae(model, dataset_name):
    test_loader = test_dataset(
        image_root=opt.test_path + f'/{dataset_name}/Imgs/',
        gt_root=opt.test_path + f'/{dataset_name}/GT/',
        testsize=opt.trainsize
    )
    if test_loader.size == 0:
        raise RuntimeError(f'Validation dataset "{dataset_name}" is empty: {opt.test_path}/{dataset_name}')

    mae_sum = 0.0
    for _ in range(test_loader.size):
        image, gt, _ = test_loader.load_data()
        gt = np.asarray(gt, np.float32)
        gt /= (gt.max() + 1e-8)
        image = image.cuda()

        res, res1 = model(image)
        res = F.upsample(res[-1] + res1, size=gt.shape, mode='bilinear', align_corners=False)
        res = res.sigmoid().data.cpu().numpy().squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)
        mae_sum += np.sum(np.abs(res - gt)) * 1.0 / (gt.shape[0] * gt.shape[1])

    return mae_sum / test_loader.size


def val(model, epoch, save_path, writer):
    """Validate and update best checkpoint."""
    global best_mae_dict, best_epoch
    model.eval()
    with torch.no_grad():
        mae_results = {}
        for dataset_name in EVAL_DATASETS:
            mae = _eval_dataset_mae(model, dataset_name)
            mae_results[dataset_name] = mae
            writer.add_scalar(f'MAE/{dataset_name}', torch.tensor(mae), global_step=epoch)

        cond_camo = (mae_results['CAMO'] < best_mae_dict['CAMO']) or (mae_results['CAMO'] < BEST_THRESHOLDS['CAMO'])
        cond_cod10k = (mae_results['COD10K'] < best_mae_dict['COD10K']) or (mae_results['COD10K'] < BEST_THRESHOLDS['COD10K'])
        cond_nc4k = (mae_results['NC4K'] < best_mae_dict['NC4K']) or (mae_results['NC4K'] < BEST_THRESHOLDS['NC4K'])
        should_update_best = cond_camo and cond_cod10k and cond_nc4k

        mae_msg = (
            f"Epoch: {epoch} | "
            f"MAE_CAMO={mae_results['CAMO']:.6f}, "
            f"MAE_COD10K={mae_results['COD10K']:.6f}, "
            f"MAE_CHAMELEON={mae_results['CHAMELEON']:.6f}, "
            f"MAE_NC4K={mae_results['NC4K']:.6f}"
        )
        rule_msg = (
            f"Rule(CAMO/COD10K/NC4K)=({cond_camo}/{cond_cod10k}/{cond_nc4k}) -> update={should_update_best} | "
            f"bestMAE={best_mae_dict}, bestEpoch={best_epoch}"
        )
        print(mae_msg)
        print(rule_msg)
        logging.info('[Val Info] ' + mae_msg)
        logging.info('[Val Rule] ' + rule_msg)

        if should_update_best:
            for dataset_name in BEST_RULE_DATASETS:
                best_mae_dict[dataset_name] = min(best_mae_dict[dataset_name], mae_results[dataset_name])
            best_epoch = epoch
            torch.save(model.state_dict(), save_path + 'Net_epoch_best.pth')
            msg = f'Save state_dict successfully! Best epoch:{epoch}.'
            print(msg)
            logging.info(msg)


def train(
    train_loader,
    model,
    optimizer,
    epoch,
    test_path,
    reflection_enabled=False,
    reflection_files=None,
    reflection_sigma_range=(0.5, 6.5),
    reflection_alpha_range=(0.4, 0.6),
    reflection_microbatch=0,
):
    model.train()
    global best
    size_rates = [1]
    loss_P2_record = AvgMeter()
    for i, pack in enumerate(train_loader, start=1):
        for rate in size_rates:
            optimizer.zero_grad()
            images, gts = pack
            images = Variable(images).cuda()
            gts = Variable(gts).cuda()
            T_gt = images.clone()
            if reflection_enabled and reflection_files:
                with torch.no_grad():
                    images = apply_gpu_reflection(
                        images,
                        reflection_files,
                        reflection_sigma_range,
                        reflection_alpha_range,
                        reflection_microbatch,
                    )
            trainsize = int(round(opt.trainsize * rate / 32) * 32)
            if rate != 1:
                images = F.upsample(images, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
                gts = F.upsample(gts, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
                T_gt = F.upsample(T_gt, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
            P1, P2, T_recons = model(images, return_recons=True)
            losses = [structure_loss(out, gts) for out in P1]
            loss_p1=0
            gamma=0.2
            for it in range(len(P1)):
                loss_p1 += (gamma * it) * losses[it]


            loss_P2 = structure_loss(P2, gts)

            loss_T = 0.0
            if T_recons is not None and len(T_recons) > 0:
                for T_hat in T_recons:
                    loss_T = loss_T + F.l1_loss(T_hat, T_gt)
                loss_T = loss_T / len(T_recons)

            loss = loss_p1 + loss_P2 + opt.lambda_t * loss_T
            loss.backward()
            clip_gradient(optimizer, opt.clip)
            optimizer.step()
            if rate == 1:
                loss_P2_record.update(loss_P2.data, opt.batchsize)
        if i % 20 == 0 or i == total_step:
            print('{} Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], '
                  ' lateral-5: {:0.4f}]'.
                  format(datetime.now(), epoch, opt.epoch, i, total_step,
                         loss_P2_record.show()))
            logging.info('{} Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], '
                  ' lateral-5: {:0.4f}]'.
                  format(datetime.now(), epoch, opt.epoch, i, total_step,
                         loss_P2_record.show()))
    save_path = opt.save_path
    if epoch % opt.epoch_save == 0:
        torch.save(model.state_dict(), save_path + str(epoch) + 'RAPIRNet-PVT.pth')
    
if __name__ == '__main__':
    model_name = 'RAPIRNet'
    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int, default=100, help='number of training epochs (default: %(default)s)')
    parser.add_argument('--lr', type=float,default=5e-5, help='learning rate')
    parser.add_argument('--optimizer', type=str,default='AdamW', help='choosing optimizer AdamW or SGD')
    parser.add_argument('--augmentation',default=False, help='choose to do random flip rotation')
    parser.add_argument('--batchsize', type=int,default=4, help='training batch size')
    parser.add_argument('--trainsize', type=int,default=704, help='training dataset size,candidate=352,704,1056')
    parser.add_argument('--clip', type=float,default=0.5, help='gradient clipping margin')
    parser.add_argument('--load', type=str, default=None, help='train from checkpoints')
    parser.add_argument('--decay_rate', type=float,default=0.1, help='decay rate of learning rate')
    parser.add_argument('--decay_epoch', type=int,default=50, help='every n epochs decay learning rate')
    parser.add_argument('--data_root', type=str, default=None, help='root directory containing TrainDataset/TestDataset')
    parser.add_argument('--train_path', type=str,default='PATH_TO_TRAIN_DATASET',help='path to train dataset')
    parser.add_argument('--test_path', type=str,default='PATH_TO_TEST_DATASET',help='path to testing dataset')
    parser.add_argument('--save_path', type=str,default='./checkpoints/'+model_name+'/')
    parser.add_argument('--epoch_save', type=int,default=5, help='every n epochs to save model')
    parser.add_argument('--reflection_dir', type=str, default=None, help='directory of reflection_layer (default: sibling of train_path)')
    parser.add_argument('--reflection_aug', dest='reflection_aug', action='store_true', default=True,
                        help='enable on-the-fly reflection augmentation (default: True)')
    parser.add_argument('--no_reflection_aug', dest='reflection_aug', action='store_false', help='disable reflection augmentation')
    parser.add_argument('--reflection_microbatch', type=int, default=0,
                        help='micro-batch size for reflection blending (0 = whole batch)')
    parser.add_argument('--reflection_sigma_range', type=float, nargs='*', default=[0.5, 6.5],
                        help='range for gaussian blur sigma of reflection layer')
    parser.add_argument('--reflection_alpha_range', type=float, nargs='*', default=[0.4, 0.6],
                        help='range for alpha when blending reflection layer')
    parser.add_argument('--iterations', type=int, default=4, help='number of ACE/DPIR iterations per forward')
    parser.add_argument('--ace_ckpt', type=str, default=None, help='optional checkpoint path for ACE')
    parser.add_argument('--ace_norm', type=str, default=None,
                        help='normalization for ACE condition vector (layernorm|tanh|sigmoid)')
    parser.add_argument('--init_bias_coeff', type=float, default=0.2,
                        help='strength for level-4 initialization bias in DPIR')
    parser.add_argument('--gate_coeff', type=float, default=0.5, help='strength for channel gates in DPIR')
    parser.add_argument('--trainable_ace_stages', type=int, default=1,
                        help='number of ACE stages to keep trainable (>=0)')
    parser.add_argument('--no_ace_pretrained', action='store_true',
                        help='disable pretrained initialization for ACE')
    parser.add_argument('--lambda_t', type=float, default=0.1,
                        help='weight for transmission-layer reconstruction loss')
    opt = parser.parse_args()

    env_data_root = os.environ.get('RAPIRNET_DATA_ROOT')
    selected_root = opt.data_root or env_data_root
    if selected_root:
        opt.train_path = os.path.join(selected_root, 'TrainDataset')
        opt.test_path = os.path.join(selected_root, 'TestDataset')


    if not os.path.exists(opt.save_path):
        os.makedirs(opt.save_path)

    logging.basicConfig(filename=opt.save_path + 'log.log',
                        format='[%(asctime)s-%(filename)s-%(levelname)s:%(message)s]',
                        level=logging.INFO, filemode='a', datefmt='%Y-%m-%d %I:%M:%S %p')
    logging.info("Network-Train")


    model = RAPIRNet(
        iterations=opt.iterations,
        ace_ckpt=opt.ace_ckpt,
        ace_norm=opt.ace_norm,
        init_bias_coeff=opt.init_bias_coeff,
        ace_pretrained=not opt.no_ace_pretrained,
        trainable_ace_stages=opt.trainable_ace_stages,
    ).cuda()


    if opt.load is not None:
        pretrained_dict = torch.load(opt.load, weights_only=True)
        print('!!!!!!Sucefully load model from!!!!!! ', opt.load)
        load_matched_state_dict(model, pretrained_dict)

    print('model paramters',sum(p.numel() for p in model.parameters() if p.requires_grad))

    best = 0

    params = model.parameter_groups(opt.lr) if hasattr(model, 'parameter_groups') else model.parameters()

    if opt.optimizer == 'AdamW':
        optimizer = torch.optim.AdamW(params, opt.lr, weight_decay=1e-4)
    else:
        optimizer = torch.optim.SGD(params, opt.lr, weight_decay=1e-4, momentum=0.9)

    print(optimizer)
    image_root = os.path.join(opt.train_path, 'Imgs') + '/'
    gt_root = os.path.join(opt.train_path, 'GT') + '/'

    train_loader = get_loader(image_root, gt_root, batchsize=opt.batchsize, trainsize=opt.trainsize,
                              augmentation=opt.augmentation)
    total_step = len(train_loader)

    writer = SummaryWriter(opt.save_path + 'summary')

    reflection_sigma_range = parse_range(opt.reflection_sigma_range, (0.5, 6.5))
    reflection_alpha_range = parse_range(opt.reflection_alpha_range, (0.4, 0.6))
    reflection_files = []
    if opt.reflection_aug:
        try:
            reflection_dir = derive_reflection_dir(opt.train_path, opt.reflection_dir)
            reflection_files = list_reflection_files(reflection_dir)
            print(f'Using reflection_layer from: {reflection_dir} ({len(reflection_files)} files)')
        except Exception as exc:
            print(f'[Warning] Reflection augmentation disabled: {exc}')
            opt.reflection_aug = False

    print("#" * 20, "Start Training", "#" * 20)
    best_mae_dict = {k: float('inf') for k in BEST_RULE_DATASETS}
    best_epoch = 0
    for epoch in range(1, opt.epoch + 1):
        adjust_lr(optimizer, opt.lr, epoch, 0.1, 200)
        train(
            train_loader,
            model,
            optimizer,
            epoch,
            opt.save_path,
            reflection_enabled=opt.reflection_aug,
            reflection_files=reflection_files,
            reflection_sigma_range=reflection_sigma_range,
            reflection_alpha_range=reflection_alpha_range,
            reflection_microbatch=opt.reflection_microbatch,
        )
        val(model, epoch, opt.save_path, writer)
