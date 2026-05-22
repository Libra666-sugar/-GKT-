from collections import defaultdict
import os

import numpy as np
import torch
import torch.nn as nn
import pickle

from torch.nn import Module, Embedding, Parameter, Sequential, Linear, ReLU, \
    Dropout, MultiheadAttention, GRU
from torch.nn.init import kaiming_normal_
from torch.nn.functional import one_hot, binary_cross_entropy
from sklearn import metrics


def mlp(in_size, out_size):
    return Sequential(
        Linear(in_size, out_size),
        ReLU(),
        Dropout(),
        Linear(out_size, out_size),
    )


class GKT(Module):
    '''
        Args:
            num_q: the total number of the questions(KCs) in the given dataset
            emb_size: the dimension of the embedding vectors in this model
            hidden_size: the dimension of the hidden vectors in this model
            num_attn_heads:
                the number of the attention heads in the multi-head attention
                module in this model.
                This argument would be used when the method is MHA.

        Note that this implementation is not exactly the same as the original
        paper. The erase-add gate was not implemented since the reason for
        the gate can't be found. And the batch normalization in MLP was not
        implemented because of the simplicity.
    '''
    def __init__(self, num_q, hidden_size, num_attn_heads, method):
        super().__init__()
        self.num_q = num_q  # 知识点数量
        self.hidden_size = hidden_size  # 知识点维度

        self.x_emb = Embedding(self.num_q * 2, self.hidden_size)
        self.q_emb = Parameter(torch.Tensor(self.num_q, self.hidden_size))

        kaiming_normal_(self.q_emb)

        self.init_h = Parameter(torch.Tensor(self.num_q, self.hidden_size)) # 模型初始状态建模

        self.mlp_self = mlp(self.hidden_size * 2, self.hidden_size) # 输入维度 self.hidden_size * 2：因为输入是 “知识点当前隐藏状态（ht） + 答题行为特征（xt_emb）” 的拼接向量（各 hidden_size 维，拼接后是 2 倍维度）；

        self.gru = GRU(
            self.hidden_size * 2,
            self.hidden_size,
            batch_first=True
        )

        self.bias = Parameter(torch.Tensor(1, self.num_q, 1))
        self.out_layer = Linear(self.hidden_size, 1, bias=False)

    def forward(self, q, r):
        '''
            Args:
                q: the question(KC) sequence with the size of [batch_size, n]
                r: the response sequence with the size of [batch_size, n]

            Returns:
                y: the knowledge level about the all questions(KCs)
                h: the hidden states of the all questions(KCs)
        '''
        batch_size = q.shape[0]

        x = q + self.num_q * r # 构造每个知识点+作答结果的序列

        x_emb = self.x_emb(x) # 转化为向量
        q_emb = self.q_emb.unsqueeze(0).repeat(batch_size, 1, 1) 
        # - self.q_emb 原始形状 [100,64]（100个知识点的静态嵌入）；
        # - unsqueeze(0) → [1,100,64]（加批次维度）；
        # - repeat(32,1,1) → [32,100,64]（复制32份，每个学生对应一份）。

        q_onehot = one_hot(q, self.num_q)
        # 步骤1：将知识点序列q转为one-hot编码（方便后续筛选当前答题的知识点）
        # 示例：q中某位置是5 → one-hot后该位置是[0,0,0,0,0,1,0,...]（第5位为1）

        ht = self.init_h.unsqueeze(0).repeat(batch_size, 1, 1)
        # 步骤2：初始化所有知识点的隐藏状态（扩展到批次维度）
        # 拆解：
        # - self.init_h 原始形状 [100,64]（所有知识点的初始掌握状态）；
        # - unsqueeze(0)+repeat → 扩展到[32,100,64]（32个学生的初始状态）。

        h = [ht]
        y = []
        # 步骤3：初始化列表保存所有时间步的隐藏状态和预测结果

# 循环的前提：维度重排（把[batch, seq_len, dim]转为[seq_len, batch, dim]，方便逐时间步遍历）
        for t,(xt_emb, qt, qt_onehot) in enumerate(zip(
            x_emb.permute(1, 0, 2), q.permute(1, 0), q_onehot.permute(1, 0, 2)
        )):
            # 子步骤1：聚合（Aggregate）→ 融合当前答题特征和知识点特征
            ht_ = self.aggregate(xt_emb, qt_onehot, q_emb, ht)
            # - 对当前答题的知识点：融合“隐藏状态+答题行为特征”；
            # - 对其他知识点：融合“隐藏状态+知识点静态特征”；
            # - 输出是拼接后的特征（64+64=128维）。

            ht = self.update(ht, ht_, qt, qt_onehot)
            # 子步骤2：更新（Update）→ 用GRU更新所有知识点的隐藏状态
            # - 对当前答题的知识点：用mlp_self处理（自身更新）；
            # - 对其他知识点：用f_neighbor处理（依赖更新，子类PAM/MHA实现）；
            # - 输入GRU融合特征，输出新的隐藏状态（更新学生的知识状态）。

            # 子步骤3：预测（Predict）→ 基于新隐藏状态预测所有知识点的掌握概率
            yt = self.predict(ht)
             
    
           # 子步骤4：保存当前时间步的结果
            h.append(ht)
            y.append(yt)

        # 步骤1：把列表转为张量（维度规整）
        h = torch.stack(h, dim=1)
        y = torch.stack(y, dim=1)

        return y, h

    def aggregate(self, xt_emb, qt_onehot, q_emb, ht):
        xt_emb = xt_emb.unsqueeze(1).repeat(1, self.num_q, 1)
        qt_onehot = qt_onehot.unsqueeze(-1)

        ht_ = qt_onehot * torch.cat([ht, xt_emb], dim=-1) + \
            (1 - qt_onehot) * torch.cat([ht, q_emb], dim=-1)

        return ht_

    def f_self(self, ht_):
        return self.mlp_self(ht_)

    def f_neighbor(self, ht_, qt):
        pass

    def update(self, ht, ht_, qt, qt_onehot):
        qt_onehot = qt_onehot.unsqueeze(-1)

         

        m = qt_onehot * self.f_self(ht_) + \
            (1 - qt_onehot) *self.f_neighbor(ht_, qt)

        ht, _ = self.gru(
            torch.cat([m, ht], dim=-1)
        )

        return ht

    def predict(self, ht):
        return torch.sigmoid(self.out_layer(ht) + self.bias).squeeze()

    def train_model(
        self, train_loader, test_loader, num_epochs, opt, ckpt_path
    ):
        '''
            Args:
                train_loader: the PyTorch DataLoader instance for training
                test_loader: the PyTorch DataLoader instance for test
                num_epochs: the number of epochs
                opt: the optimization to train this model
                ckpt_path: the path to save this model's parameters
        '''
        print("[Debug] 进入train_model函数") # 添加这行
        print(f"[Data Debug] 训练集总批次数 (len(train_loader)): {len(train_loader)}")
        aucs = []
        loss_means = []

        max_auc = 0

        for i in range(1, num_epochs + 1):
            print(f"[Debug] 开始第 {i} 个epoch") # 添加这行
            loss_mean = []

            for data in train_loader:
                print(f"[Debug] 获取到一个batch的数据") # 添加这行
                q, r, qshft, rshft, m = data
                self.train()
                y, _ = self(q.long(), r.long())
                y = (y * one_hot(qshft.long(), self.num_q)).sum(-1)
                #collect_index = qshft.unsqueeze(-1).long()
                #y_selected = torch.gather(y, dim=-1, index=collect_index).squeeze(-1)
                y = torch.masked_select(y, m)
                t = torch.masked_select(rshft, m)
                opt.zero_grad()
                print(y,t)
                # 在计算损失前添加
                if torch.isnan(y).any() or torch.isinf(y).any():
                     print(f"[ERROR] Epoch {i}: 预测值出现NaN/Inf,正在跳过该batch。")
                     continue  # 跳过有问题的batch，避免崩溃
                loss = binary_cross_entropy(y, t)
                loss.backward()
                opt.step()

                loss_mean.append(loss.detach().cpu().numpy())

            with torch.no_grad():
                for data in test_loader:
                    q, r, qshft, rshft, m = data

                    self.eval()

                    y, _ = self(q.long(), r.long())
                    y = (y * one_hot(qshft.long(), self.num_q)).sum(-1)

                    y = torch.masked_select(y, m).detach().cpu()
                    t = torch.masked_select(rshft, m).detach().cpu()

                    auc = metrics.roc_auc_score(
                        y_true=t.numpy(), y_score=y.numpy()
                    )

                    loss_mean = np.mean(loss_mean)

                    print(
                        "Epoch: {},   AUC: {},   Loss Mean: {}"
                        .format(i, auc, loss_mean)
                    )

                    if auc > max_auc:
                        torch.save(
                            self.state_dict(),
                            os.path.join(
                                ckpt_path, "model.ckpt"
                            )
                        )
                        max_auc = auc

                    aucs.append(auc)
                    loss_means.append(loss_mean)

        return aucs, loss_means


class PAM(GKT):
    def __init__(self, num_q, hidden_size, num_attn_heads, method):
        super().__init__(num_q, hidden_size, num_attn_heads, method)

        self.A = Parameter(torch.Tensor(self.num_q, self.num_q))
        kaiming_normal_(self.A)
        self.mlp_outgo = mlp(self.hidden_size * 4, self.hidden_size)
        self.mlp_income = mlp(self.hidden_size * 4, self.hidden_size)

    def forward(self, q, r, custom_A=None):
        # 保存原来的 A
        original_A = self.A.data.clone()
        
        # 如果传入了自定义矩阵，强制替换！
        if custom_A is not None:
           # self.A = custom_A
            self.A.data = custom_A.data

        # 调用父类的 forward（不变）
        y, h = super().forward(q, r)

        # 恢复原来的 A，不影响后续使用
        if custom_A is not None:
            self.A.data = original_A.data

        return y, h



    def f_neighbor(self, ht_, qt):
        batch_size = qt.shape[0]
        src = ht_

        tgt = torch.gather(
            ht_,
            dim=1,
            index=qt.unsqueeze(-1).unsqueeze(-1).repeat(1, 1, ht_.shape[-1])
        )

        Aij = torch.gather(
            self.A.unsqueeze(0).repeat(batch_size, 1, 1),
            dim=1,
            index=qt.unsqueeze(-1).unsqueeze(-1).repeat(1, 1, self.A.shape[-1])
        ).squeeze()

        Aji = torch.gather(
            self.A.unsqueeze(0).repeat(batch_size, 1, 1),
            dim=2,
            index=qt.unsqueeze(-1).unsqueeze(-1).repeat(1, self.A.shape[-1], 1)
        ).squeeze()


        outgo_part = Aij.unsqueeze(-1) * \
            self.mlp_outgo(
                torch.cat([tgt.repeat(1, self.num_q, 1), src], dim=-1)
            )

       
        income_part = Aji.unsqueeze(-1) * \
           self.mlp_income(
                torch.cat([tgt.repeat(1, self.num_q, 1), src], dim=-1)
            )

        return outgo_part + income_part
    


class MHA(GKT):
    def __init__(self, num_q, hidden_size, num_attn_heads, method):
        super().__init__(num_q, hidden_size, num_attn_heads, method)
        self.num_attn_heads = num_attn_heads

        #############################################################
        # These definitions are due to a bug of PyTorch.
        # Please check the following link if you want to check details:
        # https://github.com/pytorch/pytorch/issues/27623
        # https://github.com/pytorch/pytorch/pull/39402
        self.Q = Linear(
            self.hidden_size * 2,
            self.hidden_size,
            bias=False
        )
        self.K = Linear(
            self.hidden_size * 2,
            self.hidden_size,
            bias=False
        )
        self.V = Linear(
            self.hidden_size * 4,
            self.hidden_size,
            bias=False
        )
        #############################################################

        self.mha = MultiheadAttention(
            self.hidden_size,
            self.num_attn_heads,
        )

    def f_neighbor(self, ht_, qt):
        src = ht_
        tgt = torch.gather(
            ht_,
            dim=1,
            index=qt.unsqueeze(-1).unsqueeze(-1).repeat(1, 1, ht_.shape[-1])
        )

        q = self.Q(tgt)
        k = self.K(src)
        v = self.V(
            torch.cat([tgt.repeat(1, self.num_q, 1), src], dim=-1)
        )

        _, weights = self.mha(
            q.permute(1, 0, 2), k.permute(1, 0, 2), v.permute(1, 0, 2)
        )
        # Average attention weights over heads
        # https://github.com/pytorch/pytorch/blob/5fdcc20d8d96a6b42387f57c2ce331516ad94228/torch/nn/functional.py#L5257
        weights = weights.permute(0, 2, 1)

        return weights * v
    

