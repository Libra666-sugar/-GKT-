import pickle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd 
import os
import torch
import seaborn as sns
import networkx as nx



from models.gkt import PAM 
from data_loaders.assist2009 import ASSIST2009
from data_loaders.assist2015 import ASSIST2015



def load_model_for_viz(ckpt_path, num_q, hidden_size):
    model = PAM(num_q=num_q, hidden_size=hidden_size, num_attn_heads=2,method='pam')
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(checkpoint)
    model.eval()
    print(f"模型加载成功，来自: {ckpt_path}")
    return model

# 使用动态路径拼接，更安全
ckpt_path = os.path.join('ckpts', 'gkt', 'ASSIST2015','model.ckpt')
print(f"尝试寻找文件: {ckpt_path}")
print(f"文件是否存在: {os.path.exists(ckpt_path)}")
dataset = ASSIST2015(None)
num_q = dataset.num_q
your_hidden_size = 30
# 取出所有学生的答题序列长度
seq_lengths = [len(seq) for seq in dataset.q_seqs]

# 计算核心统计量（论文直接用）
mean_len = np.mean(seq_lengths)
median_len = np.median(seq_lengths)
q25_len = np.percentile(seq_lengths, 25)
q75_len = np.percentile(seq_lengths, 75)
q95_len = np.percentile(seq_lengths, 95)
min_len = np.min(seq_lengths)
max_len = np.max(seq_lengths)

# 打印结果（直接复制进论文）
print("="*50)
print(" ASSIST2009 数据集序列长度统计 ")
print("="*50)
print(f"学生总数：{len(seq_lengths)}")
print(f"序列长度均值：{mean_len:.2f}")
print(f"序列长度中位数：{median_len:.2f}")
print(f"25% 分位：{q25_len:.0f}")
print(f"75% 分位：{q75_len:.0f}")
print(f"95% 分位：{q95_len:.0f}")
print(f"最小长度：{min_len}")
print(f"最大长度：{max_len}")

model = load_model_for_viz(ckpt_path, num_q, your_hidden_size)


# 获取当前工作目录，帮助你理解相对路径的起点
print(f"当前工作目录是: {os.getcwd()}")

aucs_path = os.path.join('ckpts','gkt','ASSIST2015','aucs.pkl')
loss_path =  os.path.join('ckpts','gkt','ASSIST2015','loss_means.pkl')

# 加载数据
with open(aucs_path, 'rb') as f:  # 请确保文件路径正确
    aucs = pickle.load(f)
with open(loss_path, 'rb') as f:
    losses = pickle.load(f)

print(f"训练了 {len(aucs)} 个epoch")
print(f"最终测试集 AUC: {aucs[-1]:.4f}")
print(f"最高测试集 AUC: {max(aucs):.4f} (在第 {aucs.index(max(aucs)) + 1} 个epoch)")

plt.figure(figsize=(10, 4))

# 子图1：AUC变化曲线
plt.subplot(1, 2, 1)
plt.plot(aucs, 'b-', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Test AUC')
plt.title('Model Performance Convergence')
plt.grid(True, linestyle='--', alpha=0.5)
# 标记最佳AUC点
best_epoch = aucs.index(max(aucs))
plt.scatter(best_epoch, max(aucs), color='red', s=50, zorder=5, label=f'Best: {max(aucs):.4f}')
plt.legend()

# 子图2：Loss变化曲线
plt.subplot(1, 2, 2)
plt.plot(losses, 'r-', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Training Loss')
plt.title('Training Loss Convergence')
plt.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('training_curves.png', dpi=300, bbox_inches='tight') # 保存为高清图片，可直接插入论文
plt.show()

# 计算关键统计量
print("\n=== 训练过程分析 ===")
print(f"1. AUC 提升幅度: {aucs[-1] - aucs[0]:.4f}")
print(f"2. AUC 达到95%最大值所需的epoch数: {next(i for i, auc in enumerate(aucs) if auc > 0.95 * max(aucs)) + 1}")
print(f"3. 最后5个epoch AUC的波动（标准差）: {np.std(aucs[-5:]):.6f}")

# 判断过拟合迹象
if len(aucs) > 10:
    late_improvement = aucs[-1] - aucs[-10]
    if late_improvement < 0.005:
        print("4. 训练后期AUC提升微弱（<0.005），模型可能已充分收敛。")

print(f"5.LOSS下降幅度:{losses[-1]-losses[0]:.4f}")
best_epoch1 = losses.index(max(losses))
print(f"6.最终LOSS:{losses[-1]:.4f}")
print(f"7.最低LOSS:{min(losses):.4f}(在第 {losses.index(min(losses)) + 1} 个epoch)")
print(f"8.最后5个epoch LOSS的波动（标准差）:{np.std(losses[-5:]):.6f}")




A_matrix = model.A.data.cpu().numpy()  # 形状: [num_q, num_q]
print(f"邻接矩阵A的形状: {A_matrix.shape}")
print(f"A中元素范围: [{A_matrix.min():.4f}, {A_matrix.max():.4f}]")
plt.figure(figsize=(12, 10))
# 使用seaborn绘制热力图，颜色越暖（黄/红）表示依赖强度越大
heatmap = sns.heatmap(A_matrix,
                      cmap='YlOrRd',      # 黄-橙-红渐变色，非常适合表示强度
                      square=True,        # 使单元格为正方形
                      linewidths=0.1,     # 单元格间细线，增加可读性
                      linecolor='gray',
                      cbar_kws={"shrink": 0.8, "label": "Dependency Strength"})
plt.title('Learned Knowledge Dependency Matrix (A)', fontsize=16, pad=20)
plt.xlabel('Target Knowledge Point ID', fontsize=12)
plt.ylabel('Source Knowledge Point ID', fontsize=12)

if num_q > 50:
    heatmap.set_xticks([])
    heatmap.set_yticks([])
    plt.xlabel('Target KP (IDs hidden for clarity)')
    plt.ylabel('Source KP (IDs hidden for clarity)')
else:
    # 如果不多，可以显示每个刻度
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)

plt.tight_layout()
plt.savefig('dependency_matrix_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()


# 分析部分
print("矩阵数值分析")
print(f"矩阵均值：{A_matrix.mean():.6f}")
print(f"矩阵绝对值均值：{np.abs(A_matrix).mean():.6f}")
A = np.abs(A_matrix)
print(f"矩阵前 80% 分位值：{np.percentile(A_matrix, 80):.6f}")
print(f"矩阵前 60% 分位值：{np.percentile(A_matrix, 60):.6f}")
print(f"矩阵前 40% 分位值：{np.percentile(A_matrix, 40):.6f}")
print(f"矩阵前 20% 分位值：{np.percentile(A_matrix, 20):.6f}")
print(f"矩阵前 80% 分位值：{np.percentile(A, 80):.6f}")
print(f"矩阵前 60% 分位值：{np.percentile(A, 60):.6f}")
print(f"矩阵前 40% 分位值：{np.percentile(A, 40):.6f}")
print(f"矩阵前 20% 分位值：{np.percentile(A, 20):.6f}")


print("\n矩阵中关键知识点（边数量最多的 Top20）")
# 计算每个节点的出边和入边数量（权重大于80%分位数的边）
edge_count = []
threshold_80 = np.percentile(A_matrix, 80)
for i in range(A_matrix.shape[0]):
    out_degree = (A_matrix[i] > threshold_80).sum()       # 出边
    in_degree = (A_matrix[:, i] > threshold_80).sum()     # 入边
    total = out_degree + in_degree
    edge_count.append( (total,out_degree,in_degree, i) )

# 按出边数量从大到小排序
edge_count.sort(reverse=True)

# 打印前20个关键知识点
for idx, (cnt, out_degree,in_degree,qid) in enumerate(edge_count[:20]):
    print(f"  {idx+1}. 知识点 {qid:3d} | 边数量：{cnt:3d} | 出度数量：{out_degree:3d} | 入度数量：{in_degree:3d}")
print("="*50)


print("\n" + "="*60)
print("🔍 强依赖关系（依赖强度 > 0.6）")
print("格式：知识点 i → 知识点 j  |  依赖强度")
print("="*60)

# 阈值设置为 0.6
threshold = 0.6
strong_dependencies = []

# 遍历整个依赖矩阵
for i in range(A_matrix.shape[0]):
    for j in range(A_matrix.shape[1]):
        # 跳过自己到自己的依赖（可选，去掉注释即可开启）
        # if i == j:
        #     continue
        value = A_matrix[i, j]
        if value > threshold:
            strong_dependencies.append((i, j, value))

# 按依赖强度从大到小排序
strong_dependencies.sort(key=lambda x: x[2], reverse=True)

# 打印结果
if len(strong_dependencies) == 0:
    print("未找到强度大于 0.6 的依赖关系")
else:
    for idx, (i, j, val) in enumerate(strong_dependencies):
        print(f"  {idx+1:2d}. 知识点 {i:3d} → 知识点 {j:3d} | 强度: {val:.4f}")

    print(f"\n✅ 共找到 {len(strong_dependencies)} 个强度 > 0.6 的依赖关系")