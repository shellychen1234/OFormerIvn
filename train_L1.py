import numpy as np
import torch
import time 
import torch.nn as nn
from torchvision import models
from math import ceil
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from torch.utils.data.dataloader import default_collate
from torch.nn.parallel import DistributedDataParallel
from timeit import default_timer
import OpenFWI.utils as utils
import json 
import sys
import os
import OpenFWI.transforms as T
from OpenFWI.scheduler import WarmupMultiStepLR
import OpenFWI.network as network
import datetime 
from OpenFWI.loss import FocalLoss1, FocalLoss0
from torch.utils.data import RandomSampler, DataLoader
from torchvision.transforms import Compose
from OpenFWI.dataset import FWIDataset, LDataset, L2dDataset, FLDataset

step = 0
loss_history_focal = []

loss_history_val_focal=[]

def train_one_epoch(model, task, criterion, optimizer, lr_scheduler,
                    dataloader, device, epoch, with_source):
    global step
    global loss_history_focal
    model.train()

    train_loss = 0
    t1 = default_timer()
    if task != 'loc_xz' and  task != 'loc_2dsr':
        for data, source, label in dataloader:
            optimizer.zero_grad()
            data, source, label = data.to(device), source.to(device), label.to(device)
            if with_source == 1:
                output = model(data, source)
            else:
                output = model(data)
            #loss, loss_g1v, loss_g2v = criterion(output, label)
            loss  = criterion(output, label)
            loss.backward()
            optimizer.step()

            loss_val = loss.item()


            step += 1
            lr_scheduler.step()
            train_loss += loss_val
    else:
        for data, source_x, source_z, label in dataloader:
            optimizer.zero_grad()
            data, source_x, source_z, label = data.to(device), source_x.to(device), source_z.to(device), label.to(device)
            if with_source == 1:
                output = model(data, source_x, source_z)
            else:
                output = model(data)
            #loss, loss_g1v, loss_g2v = criterion(output, label)
            loss  = criterion(output, label)
            loss.backward()
            optimizer.step()

            loss_val = loss.item()


            step += 1
            lr_scheduler.step()
            train_loss += loss_val

    #print("dataloader:",len(dataloader))
    train_loss /= len(dataloader)
    loss_history_focal.append(train_loss)
    t2 = default_timer()
    print('Train epoch {:d} , Loss = {:.6f}, using {:.6f}s'.format(
        epoch, loss_val, t2 - t1))


def evaluate(model, criterion, dataloader, device, with_source):
    model.eval()
    global loss_history_focal
    test_loss = 0
    #mse0, mae0 = 0., 0.


    with torch.no_grad():
        label_tensor, label_pred_tensor = [], []  # store normalized prediction & gt in tensorS
        t1 = default_timer()
        for data, source_x, label in dataloader:
            data = data.to(device, non_blocking=True)
            source_x = source_x.to(device, non_blocking=True)
            #source_z = source_z.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            
            #if with_source == 1:
            #    output = model(data, source_x, source_z)
            #else:
            output = model(data,source_x)

            loss  = criterion(output, label)
            test_loss += loss.item()
            #mse0 += mse.item()
            #mae0 += mse.item()
            

    test_loss /= len(dataloader)
    #mse0 /= len(dataloader)
    #mse0 /= len(dataloader)

    t2 = default_timer()
    loss_history_val_focal.append(test_loss)

    print('Test Loss = {:.6f},  using {:.6f}s'.format(
        test_loss,  t2 - t1))
    return test_loss

def train(args):
    global loss_history_focal
    global step
    print(args)

    utils.mkdir(args.output_path)
    torch.backends.cudnn.benchmark = True

    with open('dataset_config.json') as f:
        try:
            ctx = json.load(f)[args.dataset]
        except KeyError:
            print('Unsupported dataset.')
            sys.exit()
    if datatype != 'marmousi':
        ctx['file_size'] = 500
    else:
        ctx['file_size'] = 20

    # Normalize data and label to [-1, 1]
    transform_data = Compose([
        T.LogTransform(k=args.k),
        T.MinMaxNormalize(T.log_transform(ctx['data_min'], k=args.k), T.log_transform(ctx['data_max'], k=1))
    ])
    transform_source = Compose([ 
        T.MinMaxNormalize(0, 700)
    ])

    transform_source_z = Compose([ 
        T.MinMaxNormalize(0, 50)
    ])

    transform_frequency = Compose([ 
        T.MinMaxNormalize(5, 25)
    ]) 
    transform_label = Compose([
        T.MinMaxNormalize(ctx['label_min'], ctx['label_max'])
    ])

    print('Loading training data')
    if args.task == 'loc': 
        ##改dataset
        print(f'task:{args.task}')
        dataset_all = LDataset(
            args.train_anno,
            preload=True,
            sample_ratio=1,
            file_size=ctx['file_size'],
            transform_data=transform_data,
            transform_source=transform_source,
            transform_label=transform_label,
            du=args.data_url
        )
    elif args.task == 'f': 
        dataset_all = LDataset(
            args.train_anno,
            preload=True,
            sample_ratio=1,
            file_size=ctx['file_size'],
            transform_data=transform_data,
            transform_source=transform_frequency,
            transform_label=transform_label,
            du=args.data_url)
    elif args.task == 'loc_xz' or args.task == 'loc_2dsr':
        print(f'task:{args.task}')
        dataset_all = L2dDataset(
            args.train_anno,
            preload=True,
            sample_ratio=1,
            file_size=ctx['file_size'],
            transform_data=transform_data,
            transform_source_x=transform_source,
            transform_source_z=transform_source_z,
            transform_label=transform_label,
            du=args.data_url
        )
    else:
        ##改dataset
        dataset_all = FLDataset(
            args.train_anno,
            transform_data=transform_data,
            preload=True,
            sample_ratio=1,
            file_size=ctx['file_size'],
            transform_source=transform_source,
            transform_label=transform_label,
            du=args.data_url
            )
    # 区别1
    dataset_train, dataset_valid = torch.utils.data.random_split(dataset=dataset_all,
                                                                 lengths=[int(len(dataset_all) / 9 * 8+1),
                                                                          int(len(dataset_all) / 9)],
                                                                 generator=torch.Generator().manual_seed(0))
    

    train_sampler = RandomSampler(dataset_train)
    valid_sampler = RandomSampler(dataset_valid)


    dataloader_train = torch.utils.data.DataLoader(
        dataset_train, batch_size=args.batch_size,
        sampler=train_sampler, num_workers=args.workers,
        pin_memory=True, drop_last=True, collate_fn=default_collate)

    dataloader_valid = torch.utils.data.DataLoader(
        dataset_valid, batch_size=args.batch_size,
        sampler=valid_sampler, num_workers=args.workers,
        pin_memory=True, collate_fn=default_collate)

    print('Creating model',args.model)
    if args.model not in network.model_dict:
        print('Unsupported model.')
        sys.exit()
    model = network.model_dict[args.model](sample_spatial=1.0, sample_temporal=1).to(args.device)
    
    if args.if_no_focal_frequency == True:
        criterion = FocalLoss1(weights = [0.4, 0.6])
    else:
        print("mse loss + frequency loss")
        criterion = FocalLoss0(weights = [0.2, 0.8])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay)

    # Convert scheduler to be per iteration instead of per epoch
    warmup_iters = args.lr_warmup_epochs * len(dataloader_train)
    lr_milestones = [len(dataloader_train) * m for m in args.lr_milestones]
    lr_scheduler = WarmupMultiStepLR(
        optimizer, milestones=lr_milestones, gamma=args.lr_gamma,
        warmup_iters=warmup_iters, warmup_factor=1e-5)
    model_without_ddp = model

    # 区别2
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu',weights_only=False)
        model_without_ddp.load_state_dict(network.replace_legacy(checkpoint['model']))
        optimizer.load_state_dict(checkpoint['optimizer'])
        lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
        args.start_epoch = checkpoint['epoch'] + 1
        step = checkpoint['step']
        lr_scheduler.milestones=lr_milestones
    else:
        args.start_epoch = 0

    print('Start training')
    best_loss = 10
    chp = 1

    for epoch in range(args.start_epoch, args.epoch):
        train_one_epoch(model, args.task, criterion, optimizer, lr_scheduler, dataloader_train,
                        args.device, epoch, args.with_source)

        loss = evaluate(model, criterion,  dataloader_valid, args.device, args.with_source)
        checkpoint = {
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'lr_scheduler': lr_scheduler.state_dict(),
            'epoch': epoch,
            'step': step}

        # Save checkpoint per epoch
        if loss < best_loss:
            os.makedirs(args.train_model_out, exist_ok=True)  # 如果 args.output_dir 是你的保存路径
            utils.save_on_master(
                checkpoint, 
                # os.path.join(args.output_path, 'checkpoint.pth'))
                os.path.join(args.train_model_out, 'checkpoint.pth'))  # nuaa
            print('saving checkpoint at epoch: ', epoch)
            chp = epoch
            best_loss = loss

        if epoch%50 == 0:
            utils.save_on_master(
                checkpoint,
                # os.path.join(args.output_path, 'checkpoint.pth'))
                os.path.join(args.train_model_out, f'epoch{epoch}.pth'))
        
        # Save checkpoint every epoch block
        print('current best loss: ', best_loss)
        print('current best epoch: ', chp)
        print(f'------{args.output_path}--- is training------')

    # loss可视化 
    # 绘制loss曲线图
    plt.figure(1)
    ax11 = plt.subplot(1, 1, 1)
    ax11.semilogy(np.arange(args.start_epoch+1, args.epoch+1), loss_history_focal, label='train')
    ax11.semilogy(np.arange(args.start_epoch+1, args.epoch+1), loss_history_val_focal, label='test')
    ax11.set_xlabel('Epochs')
    ax11.set_ylabel('Loss')
    ax11.set_title('Focal Loss')
    ax11.legend()

    pth = os.path.join(args.train_out,'loss')
    utils.mkdir(pth)
    plt.savefig(f'{pth}/FocalLoss.png')

def parse_args(model, noise, ablation, if_no_focal, datatype, task):
    print(f'datatype:{datatype}')
    if datatype == 'CVA':
        if task == 'loc' or task == 'loc_xz' or task == 'loc_2dsr':
            ds = 'curvevel-a-L'
        elif task == 'f':
            ds = 'curvevel-a-F'
        else:
            ds = 'curvevel-a-FL'
    elif datatype == 'CFA':
        if task == 'loc' or task == 'loc_xz' or task == 'loc_2dsr':
            ds = 'curvefault-a-L'
        elif task == 'f':
            ds = 'curvefault-a-F'
        else:
            ds = 'curvefault-a-FL'
    elif datatype == 'STA':
        if task == 'loc'or task == 'loc_xz' or task == 'loc_2dsr':
            ds = 'style-a-L'
        elif task == 'f':
            ds = 'style-a-F'
        else:
            ds = 'style-a-FL'
    elif datatype == 'FVB':
        if task == 'loc'or task == 'loc_xz' or task == 'loc_2dsr':
            ds = 'flatfault-a-L'
        elif task == 'f':
            ds = 'flatfault-a-F'
        else:
            ds = 'flatfault-a-FL'
    elif datatype=='marmousi' or datatype =='more_marmousi' or datatype == '1_more_marmousi' or datatype == 'only_test_more_marmousi' or datatype == '2_more_marmousi'or datatype == '70-5_more_marmousi':
        ds = 'marmousi'
    print(f'ds:{ds}')

    import argparse
    parser = argparse.ArgumentParser(description='FCN Training')
    parser.add_argument('-d', '--device', default='cuda:0', help='device')
    # *!
    parser.add_argument('-ds', '--dataset', default=ds, type=str, help='dataset name')
    parser.add_argument('-task','--task',default=task, type=str, help = 'task target')
    # Path related
    parser.add_argument('-ap', '--anno-path', default='0-split_files', help='annotation files location')
    if not noise:
        if task =='loc_xz':
            parser.add_argument('-t', '--train_anno', default=f'{datatype}_{task}_train_5_5.txt', help='name of train anno')
        else:
            parser.add_argument('-t', '--train_anno', default=f'{datatype}_{task}_train.txt', help='name of train anno')
    else:
        parser.add_argument('-t', '--train_anno', default=f'{datatype}_{task}_noise_train.txt', help='name of train anno')
    
    parser.add_argument('-fs', '--file-size', default=None, type=int, help='number of samples in each npy file')
    parser.add_argument('-ff','--if_no_focal_frequency', default=if_no_focal, type=bool, help='whether use focal frequency')
    parser.add_argument('-l', '--log-path', default = model+'_models', help='path to parent folder to save logs')
    parser.add_argument('-n', '--save-name', default= model+'-training', help='folder name for this experiment')
    parser.add_argument('-s', '--suffix', type=str, default=None, help='subfolder name for this run')

    # Model related
    parser.add_argument('--with_source', default=True, type=int, help='data with source or not')
    parser.add_argument('-m', '--model', default=model, type=str, help='inverse model name')
    parser.add_argument('-um', '--up-mode', default=None,
                        help='upsampling layer mode such as "nearest", "bicubic", etc.')
    parser.add_argument('-ss', '--sample-spatial', type=float, default=1.0, help='spatial sampling ratio')
    parser.add_argument('-st', '--sample-temporal', type=int, default=1, help='temporal sampling ratio')
    # Training related
    parser.add_argument('--lr', default=0.001, type=float, help='initial learning rate')
    parser.add_argument('-lm', '--lr_milestones', nargs='+', default=[], type=int, help='decrease lr on milestones')
    parser.add_argument('--momentum', default=0.9, type=float, help='momentum')
    parser.add_argument('--weight-decay', default=1e-4, type=float, help='weight decay (default: 1e-4)')
    parser.add_argument('--lr-gamma', default=0.1, type=float, help='decrease lr by a factor of lr-gamma')
    parser.add_argument('--lr-warmup-epochs', default=100, type=int, help='number of warmup epochs')
    parser.add_argument('-ep', '--epoch', type=int, default=500, help='epochs in a saved block')
    parser.add_argument('-j', '--workers', default=8, type=int, help='number of data loading workers (default: 16)')
    parser.add_argument('--k', default=1, type=float, help='k in log transformation')
    #parser.add_argument('--start-epoch', default=0, type=int, help='start epoch')
 
    # Loss related
    parser.add_argument('-g1v', '--lambda_g1v', type=float, default=1)
    parser.add_argument('-g2v', '--lambda_g2v', type=float, default=0)
    parser.add_argument('-g3v', '--lambda_g3v', type=float, default=0)
    parser.add_argument('-g4v', '--lambda_perceptual', type=float, default=1)
    parser.add_argument('-b', '--batch_size', default=32, type=int)
    # nuaa 
    parser.add_argument('--data_url', type=str, default='')  # data_url

    parser.add_argument('-r', '--resume', default=None, help='resume from checkpoint')
    #parser.add_argument('-r', '--resume', default=f'/data/cxy/OpenFWI/0-2-{datatype}-{task}-{model}/checkpoint.pth', help='resume from checkpoint')
    if ablation == True:
        if if_no_focal == True:
            output_path = f'0-ablation-{datatype}-{task}-{model}_no_focal_frequency0'
        else:
            output_path = f'0-ablation-{datatype}-{task}-{model}'
    elif noise == True:
        output_path = f'0-noise-{datatype}-{task}-{model}'
    else:
        output_path = f'0-2-{datatype}-{task}-{model}'
    
    parser.add_argument('-o', '--output-path', default = output_path, help='path to parent folder to save checkpoints')
    parser.add_argument('--train_model_out_path', type=str, default = '/data/cxy/OpenFWI/')  # 模型输出路径
    parser.add_argument('--train_model_out', type=str, default = output_path)  # 模型输出路径
    parser.add_argument('--train_out_path', type=str, default='/data/cxy/OpenFWI/output0/')  # 文件输出路径
    parser.add_argument('--train_out', type=str, default= output_path)  # 文件输出路径
    parser.add_argument('--train_visualized_log', type=str, default='')  # 可视化路径日志
    parser.add_argument('--gpu_num_per_node', type=int, default=1)  # GPU节点个数
    

    args = parser.parse_args()
    args.output_path = os.path.join(args.output_path, args.save_name, args.suffix or '')
    args.train_model_out = os.path.join(args.train_model_out_path, args.train_model_out, args.suffix or '')
    args.train_out = os.path.join(args.train_out_path, args.train_out, args.suffix or '')
    args.log_path = os.path.join(args.log_path, args.save_name, args.suffix or '')
    args.train_anno = os.path.join(args.anno_path, args.train_anno)
    #args.val_anno = os.path.join(args.anno_path, args.val_anno)
    if args.resume:
        args.resume = os.path.join(args.output_path, args.resume)
    return args
if __name__ == '__main__':
    model = 'OFormerIvn_loc'
    datatype = '70-5_more_marmousi'
    
    #model = 'OFormerIvn_loc_xz'
    #datatype = 'CVA'

    ablation = False
    task = 'loc'
    noise = False
    # datatype = 'CVA'
    if_no_focal = False
    args = parse_args(model,noise,ablation,if_no_focal,datatype,task) 
    start_time = default_timer()
    train(args)
    end_time = default_timer()
    print('Training time {}'.format(str(datetime.timedelta(seconds=int(end_time-start_time)))))