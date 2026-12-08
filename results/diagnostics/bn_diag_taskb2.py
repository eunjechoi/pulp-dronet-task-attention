# [CEJ-PRJ-AI] written by Claude Code (Anthropic, Claude Opus 5.5) at the author's request (2026-11-09). Run from project/ with venv/bin/python.
# Diagnostic (not part of the project code): is the shared Block 3 BN the problem in task_b2?
# A: as trained (shared BN running stats, mixed over both tasks)
# B: Block 3 copied per task, BN running stats re-estimated per task on training images (weights unchanged)
# C: control: shared Block 3, BN running stats re-estimated on both tasks mixed (same procedure as B)
import os, sys, copy, numpy as np, torch
PROJECT=os.path.abspath(os.path.join(os.path.dirname(__file__),'..','..'))  # project/ (was an absolute path; made relative 2026-12-08)
REPO=os.path.join(PROJECT,'code/pulp-dronet/tiny-pulp-dronet-v3'); os.chdir(REPO); sys.path.insert(0,REPO)
sys.path.insert(0,os.path.join(PROJECT,'code/attention'))
from torchvision import transforms
from classes import Dataset
from utility import DronetDatasetV3, load_weights_into_network
from model.dronet_v3 import ResBlock, Depthwise_Separable
from model_attention import DronetAttentionB2
torch.manual_seed(0)
dev=torch.device('cuda:0'); T=transforms.Compose([transforms.CenterCrop(200), transforms.ToTensor()])
def loader(path, part, shuffle):
    d=Dataset(path); d.initialize_from_filesystem()
    return torch.utils.data.DataLoader(DronetDatasetV3(transform=T, dataset=d, selected_partition=part), batch_size=32, shuffle=shuffle, num_workers=4)
test=loader('./dataset/testing/','test',False); train=loader('./dataset/training/','train',True)
def trunk(net,x):
    out=net.relu1(net.bn1(net.first_conv(x))); out=net.Block2(net.Block1(net.pool(out)))
    return out, net.mask(net.mask_steer(out)), net.mask(net.mask_coll(out))
def evaluate(net,b3s,b3c):
    ys,yt,cs,ct=[],[],[],[]
    with torch.no_grad():
        for x,l,_ in test:
            x=x.to(dev); out,ms,mc=trunk(net,x)
            ys.append(net.fc_steer(b3s(out*ms).flatten(1))[:,0].cpu()); cs.append(net.sig(net.fc_coll(b3c(out*mc).flatten(1))[:,0]).cpu())
            yt.append(l[:,0]); ct.append(l[:,1])
    ys,yt,cs,ct=map(torch.cat,(ys,yt,cs,ct))
    return float(((ys-yt)**2).mean().sqrt()), float(((cs>=0.5)==(ct>=0.5)).float().mean())
def recal(net,blocks_masks,nb=300):
    for b,_ in blocks_masks:
        for m in b.modules():
            if isinstance(m,torch.nn.BatchNorm2d): m.reset_running_stats(); m.momentum=None
        b.train()
    with torch.no_grad():
        for i,(x,_,_) in enumerate(train):
            if i>=nb: break
            out,ms,mc=trunk(net,x.to(dev))
            for b,k in blocks_masks: b(out*(ms if k=='s' else mc))
    for b,_ in blocks_masks: b.eval()
for name,block,dm,bp in [('rb_g1_taskb2_seed0',ResBlock,1.0,True),('dwpw_g8_taskb2_seed0',Depthwise_Separable,0.125,False)]:
    w=os.path.join(REPO,'training',name,name+'_100.pth')
    net=load_weights_into_network(w,DronetAttentionB2(depth_mult=dm,block_class=block,bypass=bp),dev).to(dev).eval()
    print(name,'A as trained       RMSE %.4f acc %.4f'%evaluate(net,net.Block3,net.Block3))
    b3=copy.deepcopy(net.Block3); bs=copy.deepcopy(net.Block3); bc=copy.deepcopy(net.Block3)
    recal(net,[(bs,'s'),(bc,'c')]); print(name,'B per-task BN       RMSE %.4f acc %.4f'%evaluate(net,bs,bc))
    recal(net,[(b3,'s'),(b3,'c')]); print(name,'C mixed BN (recal)  RMSE %.4f acc %.4f'%evaluate(net,b3,b3))
