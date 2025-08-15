import dgl
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from dgl.nn.pytorch import GraphConv, GINConv, HeteroGraphConv

from losses_info import local_global_loss_
from model_info import PriorDiscriminator, FF_local, FF_global
from loss_intra import clip_loss

# Inter-protein View
class GIN(torch.nn.Module):
    def __init__(self,  param):
        super(GIN, self).__init__()
        self.ppi_layers = 2
        self.dropout = nn.Dropout(param['dropout_ratio'])
        self.layers = nn.ModuleList()
        self.linear = nn.ModuleList()        
        self.layers.append(GINConv(nn.Sequential(nn.Linear(param['prot_hidden_dim']*3, param['ppi_hidden_dim']), 
                                                 nn.ReLU(), 
                                                 nn.Linear(param['ppi_hidden_dim'], param['ppi_hidden_dim']), 
                                                 nn.ReLU(), 
                                                 nn.BatchNorm1d(param['ppi_hidden_dim'])), 
                                                 aggregator_type='sum', 
                                                 learn_eps=True))        
        self.linear.append(nn.Linear(param['ppi_hidden_dim']+param['prot_hidden_dim']*3, param['ppi_hidden_dim']))

        for i in range(self.ppi_layers - 1):
            self.layers.append(GINConv(nn.Sequential(nn.Linear(param['ppi_hidden_dim'], param['ppi_hidden_dim']), 
                                                     nn.ReLU(), 
                                                     nn.BatchNorm1d(param['ppi_hidden_dim'])), 
                                                     aggregator_type='sum', 
                                                     learn_eps=True))
            self.linear.append(nn.Linear(param['ppi_hidden_dim']+param['prot_hidden_dim']*3, param['ppi_hidden_dim']))
    
    def reset_parameters(self):
        for l, layer in enumerate(self.layers):
            layer.reset_parameters()

        self.linear.reset_parameters()
        self.fc.reset_parameters()    
    
    def forward(self, g, x):
        f=x
        for l, layer in enumerate(self.layers):
            x = F.relu(self.linear[l](torch.cat([layer(g, x), f], dim=1)))
            x = self.dropout(x)          
        return x

#Intra-protein View
class mmEncoder(nn.Module):
    def __init__(self, param):
        super(mmEncoder, self).__init__()
        self.sequence_encoder=nn.Sequential(nn.Linear(1024, param['prot_hidden_dim']), 
                                            nn.ReLU(), 
                                            nn.Linear(param['prot_hidden_dim'],param['prot_hidden_dim'] ), 
                                            nn.ReLU(),
                                            nn.BatchNorm1d(param['prot_hidden_dim']))            

        self.g_layers = 4
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.fc = nn.ModuleList() 

        self.norms.append(nn.BatchNorm1d(param['prot_hidden_dim']))
        self.fc.append(nn.Linear(param['prot_hidden_dim'], param['prot_hidden_dim']))
        self.layers.append(HeteroGraphConv({'GSEQ' : GraphConv(7, param['prot_hidden_dim']), 
                                            'GDIS' : GraphConv(7, param['prot_hidden_dim']),
                                            'GKNN' : GraphConv(7, param['prot_hidden_dim']) }, aggregate='sum'))

        for i in range(self.g_layers - 1):
            self.norms.append(nn.BatchNorm1d(param['prot_hidden_dim']))
            self.fc.append(nn.Linear(param['prot_hidden_dim'], param['prot_hidden_dim']))
            self.layers.append(HeteroGraphConv({'GSEQ' : GraphConv(param['prot_hidden_dim'], param['prot_hidden_dim']), 
                                                'GDIS' : GraphConv(param['prot_hidden_dim'], param['prot_hidden_dim']),
                                                'GKNN' : GraphConv(param['prot_hidden_dim'], param['prot_hidden_dim'])}, aggregate='sum'))
                
        self.annotation_encoder=nn.Sequential(nn.Linear(768, param['prot_hidden_dim']), 
                                            nn.ReLU(), 
                                            nn.Linear(param['prot_hidden_dim'],param['prot_hidden_dim'] ), 
                                            nn.ReLU(),
                                            nn.BatchNorm1d(param['prot_hidden_dim'])) 
        
        self.temperature=param['temperature']

        self.hg_projection=nn.Sequential(nn.Linear(param['prot_hidden_dim'], param['prot_hidden_dim']), 
                                            nn.ReLU(), 
                                            nn.BatchNorm1d(param['prot_hidden_dim']))
        
        self.seq_projection=nn.Sequential(nn.Linear(param['prot_hidden_dim'], param['prot_hidden_dim']), 
                                            nn.ReLU(), 
                                            nn.BatchNorm1d(param['prot_hidden_dim']))
        
        self.aa_projection=nn.Sequential(nn.Linear(param['prot_hidden_dim']*2, param['prot_hidden_dim']), 
                                            nn.ReLU(), 
                                            nn.BatchNorm1d(param['prot_hidden_dim']))
        
        self.text_projection=nn.Sequential(nn.Linear(param['prot_hidden_dim'], param['prot_hidden_dim']), 
                                            nn.ReLU(), 
                                            nn.BatchNorm1d(param['prot_hidden_dim']))
        
    def forward(self,data_loader, seqvec_protein,annotation_protein, device):        
        prot_embed_list=[]

        prot_embed_list_0 = self.sequence_encoder(seqvec_protein)
        prot_embed_list_1 = self.annotation_encoder(annotation_protein)
        prot_embed_list_hg = []
        for iter, batch_graph in enumerate(data_loader):
            batch_graph.to(device)    
            h= self.encoding(batch_graph)
            batch_graph.ndata['h']=h 
            prot_embed = dgl.mean_nodes(batch_graph, 'h').detach().cpu()
            prot_embed_list_hg.append(prot_embed)
        prot_embed_list_2=torch.cat(prot_embed_list_hg, dim=0).to(device)
                
        s_projection=self.seq_projection(prot_embed_list_0)
        g_projection=self.hg_projection(prot_embed_list_2)
        loss_aa=clip_loss(s_projection,g_projection,self.temperature)

        a_projection=self.aa_projection(torch.cat([prot_embed_list_0,prot_embed_list_2],dim=1))
        t_projection=self.text_projection(prot_embed_list_1)
        loss_intra=clip_loss(a_projection,t_projection,self.temperature)

        prot_embed_list=[prot_embed_list_0,prot_embed_list_1,prot_embed_list_2]
        return torch.cat(prot_embed_list,dim=1).to(device),loss_aa,loss_intra

    def encoding(self, batch_graph):
        x = batch_graph.ndata['x']        
        for l, layer in enumerate(self.layers):        
            x = layer(batch_graph, {'amino_acid': x})
            x = self.norms[l](F.relu(self.fc[l](x['amino_acid'])))
        return x

# PPI Predictor
class Classifier(torch.nn.Module):
    def __init__(self,  param):
        super(Classifier, self).__init__()
        self.linear = nn.Linear(param['ppi_hidden_dim'], param['ppi_hidden_dim'])
        self.fc = nn.Linear(param['ppi_hidden_dim'], 7)

    def forward(self, x, ppi_list, idx):
        x=F.dropout(F.relu(self.linear(x)), p=0.5, training=self.training)
        node_id = np.array(ppi_list)[idx]
        x1 = x[node_id[:, 0]]
        x2 = x[node_id[:, 1]]
        x = self.fc(torch.mul(x1, x2))        
        return x

class clModel(nn.Module):
  def __init__(self, param, gamma=.1):
    super(clModel, self).__init__()
    self.gamma = gamma
    self.prior = True
    self.features_dim = param['prot_hidden_dim'] * 3
    self.embedding_dim = param['ppi_hidden_dim']
    self.local_d = FF_local(self.features_dim)
    self.global_d = FF_global(self.embedding_dim)

    if self.prior:
        self.prior_d = PriorDiscriminator(self.embedding_dim)

  def forward(self, embeddings, features, adj_tensor, num_proteins, num_ppis,device):    
    g_enc = self.global_d(embeddings)
    l_enc = self.local_d(features)
    measure='JSD' # ['GAN', 'JSD', 'X2', 'KL', 'RKL', 'DV', 'H2', 'W1']
    local_global_loss = local_global_loss_(l_enc, g_enc, adj_tensor, num_proteins,num_ppis, measure,device)
    eps = 1e-5
    if self.prior:
        prior = torch.rand_like(embeddings)
        term_a = torch.log(self.prior_d(prior) + eps).mean()
        term_b = torch.log(1.0 - self.prior_d(embeddings) + eps).mean()
        PRIOR = - (term_a + term_b) * self.gamma
    else:
        PRIOR = 0
    
    return local_global_loss + PRIOR

class chime_ppi(nn.Module):
    def __init__(self,param):
        super(chime_ppi,self).__init__()
        self.num=param['num']
        self.intraView = mmEncoder(param)
        self.interView = GIN(param)
        self.classifier=Classifier(param)

        self.intraffn=nn.Linear(param['prot_hidden_dim']*3, param['ppi_hidden_dim'])
        self.interffn=nn.Linear(param['ppi_hidden_dim'], param['ppi_hidden_dim'])

        self.cl_model=clModel(param)

    def forward(self, data_loader, seqvec_protein,annotation_protein, ppi_edge,ppi_list,idx, device):
        intra_embs,inter_embs,loss_aa,loss_intra=self.encoding(data_loader, seqvec_protein,annotation_protein, ppi_edge,device)

        intra_e=self.intraffn(intra_embs)
        intra_p=self.classifier(intra_e,ppi_list,idx)

        inter_e=self.intraffn(inter_embs)
        inter_p=self.classifier(inter_e,ppi_list,idx)        
        
        adj=ppi_edge.adjacency_matrix().to_dense()
        loss_cl = self.cl_model(inter_embs, intra_embs, adj, self.num, ppi_edge.num_edges(),device)
        return intra_p,inter_p,loss_aa,loss_intra,loss_cl
    
    def encoding(self,data_loader, seqvec_protein,annotation_protein, train_ppi_g,device):
        intra,loss_aa,loss_intra=self.intraView(data_loader, seqvec_protein,annotation_protein,device)
        inter=self.intraView(train_ppi_g, intra)
        return intra,inter,loss_aa,loss_intra


