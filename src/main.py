import nni
import time
import json
import math
import copy
import argparse
import warnings
import numpy as np
import os

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from tensorboardX import SummaryWriter

from utils import *
from models import *
from dataloader import *

warnings.filterwarnings("ignore", category=Warning)

def train(model, data_loader, seqvec_protein, annotation_protein, ppi_g, ppi_list, labels, index, pair_size, optimizer, scaler, loss_cls, device):
    f1_sum = 0.0
    loss_sum = 0.0

    pairs_num = math.ceil(len(index) / pair_size)
    random.shuffle(index)

    model.train()    
    for pairs in range(pairs_num):
        if pairs == pairs_num - 1:
            train_idx = index[pairs * pair_size:]
        else:
            train_idx = index[pairs * pair_size : (pairs+1) * pair_size]

        optimizer.zero_grad()
        with torch.cuda.amp.autocast():
            output_intra,output,loss_aa,loss_intra,loss_cl = model(data_loader, seqvec_protein,annotation_protein, ppi_g, ppi_list, train_idx,device)
            loss_class = loss_cls(output_intra, labels[train_idx]) + loss_cls(output, labels[train_idx])
            loss=loss_class + param['alpha'] * loss_aa + param['beta'] * loss_intra + param['gamma'] * loss_cl
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        loss_sum += loss.item()
        f1_score = cal_metrics(output.detach().float().cpu(), labels[train_idx].detach().cpu())
        f1_sum += f1_score
    return loss_sum / pairs_num, f1_sum / pairs_num

def evaluate(model, data_loader, seqvec_protein, annotation_protein, ppi_g, ppi_list, labels, index, pair_size, loss_cls, device, mode='metric'):
    loss_sum=0.0
    eval_output_list = []
    eval_labels_list = []

    pairs_num = math.ceil(len(index) / pair_size)

    model.eval()
    with torch.no_grad():
        for pairs in range(pairs_num):
            if pairs == pairs_num - 1:
                eval_idx = index[pairs * pair_size:]
            else:
                eval_idx = index[pairs * pair_size : (pairs+1) * pair_size]

            output_intra,output,loss_aa,loss_intra,loss_cl= model(data_loader, seqvec_protein,annotation_protein, ppi_g, ppi_list, eval_idx,device)

            eval_output_list.append(output.detach())
            eval_labels_list.append(labels[eval_idx].detach())

            if mode=='metric':
                loss_class = loss_cls(output_intra, labels[eval_idx])+loss_cls(output, labels[eval_idx])
                loss=loss_class + param['alpha'] * loss_aa + param['beta'] * loss_intra + param['gamma'] * loss_cl                
                loss_sum += loss.item()

        f1_score = cal_metrics(torch.cat(eval_output_list, dim=0).cpu(), torch.cat(eval_labels_list, dim=0).cpu())

    if mode == 'metric':
        return loss_sum / pairs_num, f1_score
    elif mode == 'output':
        return f1_score, torch.cat(eval_output_list, dim=0), torch.cat(eval_labels_list, dim=0)
    
def main():
    protein_data, ppi_g, ppi_list, labels, ppi_split_dict, seqvec_protein, annotation_protein = load_data(param['dataset'], param['split_mode'], param['seed'], device)
    data_loader= DataLoader(protein_data, param['batch_size'], shuffle=False, collate_fn=collate)

    output_dir_root = "../results/{}/{}/".format(param['dataset'], timestamp)
    check_writable(output_dir_root, overwrite=False)
    output_dir = "../results/{}/{}/SEES_{}/".format(param['dataset'], timestamp, param['seed'])
    check_writable(output_dir, overwrite=False)
    log_file = open(os.path.join(output_dir, "train_log.txt"), 'a+')

    model=chime_ppi(param).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(param['learning_rate']), weight_decay=float(param['weight_decay']))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, verbose=True)
    scaler=torch.cuda.amp.GradScaler()
    loss_cls = nn.BCEWithLogitsLoss().to(device)
    
    summary_writer = SummaryWriter(output_dir_root)

    es = 0
    val_best = 0
    best_epoch = 0
    last_epoch=0

    print('train....')
    for epoch in range(1, param["max_epoch"] + 1):        
        train_loss, train_f1_score = train(model, data_loader, seqvec_protein,annotation_protein, ppi_g, ppi_list, labels, ppi_split_dict['train_index'], param['pair_size'], optimizer,scaler, loss_cls,device)
        val_loss, val_f1_score = evaluate(model, data_loader, seqvec_protein,annotation_protein, ppi_g, ppi_list, labels, ppi_split_dict['val_index'], param['pair_size'],loss_cls,device)    
        scheduler.step(train_loss)        
        summary_writer.add_scalar('loss/train', train_loss, epoch)
        summary_writer.add_scalar('loss/val', val_loss, epoch)        
        summary_writer.add_scalar('f1/train', train_f1_score, epoch)
        summary_writer.add_scalar('f1/val', val_f1_score, epoch)

        last_epoch+=1    

        if val_f1_score >= val_best:
            val_best = val_f1_score
            state = copy.deepcopy(model.state_dict())
            es = 0
            best_epoch = epoch
        else:
            es += 1

        if es == 200:
            print("Early stop!")
            break

        if (epoch - 1) % param['log_num'] == 0:
            print("Epoch {}:\n Train Loss: {:.5f}, Val Loss: {:.5f} | Train F1: {:.4f}, Val F1: {:.4f}| Val Best F1: {:.4f}| Best Epoch: {}".format(epoch, train_loss, val_loss, train_f1_score, val_f1_score, val_best, best_epoch))
            log_file.write(" Epoch: {}, Train Loss: {:.5f}, Val Loss: {:.5f} | Train F1: {:.4f}, Val F1: {:.4f}| Val Best F1: {:.4f}| Best Epoch: {}\n".format(epoch, train_loss, val_loss, train_f1_score, val_f1_score, val_best, best_epoch))
            log_file.flush()

    torch.save(state, os.path.join(output_dir, "model_state.pth"))

    print('test....')
    model.load_state_dict(state)
    test_f1, test_output, test_labels = evaluate(model, data_loader, seqvec_protein,annotation_protein, ppi_g, ppi_list, labels, ppi_split_dict['test_index'], param['pair_size'], loss_cls,device,'output')
    print("Test F1:{:.4f}".format(test_f1))
    log_file.write('Test F1:{:.4f}\n'.format(test_f1))
    log_file.flush()
    params = str(timestamp)
    for v, k in param.items():
        params=params+' '+str(k)
    log_file.write(params)

    log_file.close()

    np.save(os.path.join(output_dir, "test_output.npy"), test_output.detach().cpu().numpy())
    np.save(os.path.join(output_dir, "test_labels.npy"), test_labels.detach().cpu().numpy())

    summary_writer.close()

    return test_f1

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PyTorch DGL implementation")
    parser.add_argument("--dataset", type=str, default="SHS27k")
    parser.add_argument("--split_mode", type=str, default="dfs")
    parser.add_argument("--ppi_hidden_dim", type=int, default=1024)
    parser.add_argument("--prot_hidden_dim", type=int, default=512)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--max_epoch", type=int, default=700)
    parser.add_argument("--pair_size", type=int, default=10000)
    parser.add_argument("--dropout_ratio", type=float, default=0.6)
    parser.add_argument("--alpha", type=float, default=1)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument('--num', type=int, default=1663)
    parser.add_argument('--gpu', type=int, default=2)
    args = parser.parse_args()
    param = args.__dict__
    #param.update(nni.get_next_parameter())
    timestamp = time.strftime("%Y-%m-%d %H-%M-%S") + f"-%3d" % ((time.time() - int(time.time())) * 1000)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(param['gpu'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)
    #print(torch.cuda.current_device())

    if os.path.exists("../configs/param_configs.json"):
        param = json.loads(open("../configs/param_configs.json", 'r').read())[param['dataset']][param['split_mode']]
    param.update(nni.get_next_parameter())
    set_seed(param['seed'])    
    test_f1= main()
    nni.report_final_result(test_f1)

