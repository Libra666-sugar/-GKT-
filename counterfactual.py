import math
import random
import torch
import torch.nn as nn
import numpy as np
import os
import pickle
from models.gkt import PAM
import matplotlib.pyplot as plt
from data_loaders.assist2015 import ASSIST2015
from data_loaders.assist2009 import ASSIST2009
import networkx as nx
from scipy import stats
import matplotlib.font_manager as fm

def load_trained_model(ckpt_path, num_q, hidden_size):
    print(f"正在从 {ckpt_path} 加载模型...")
    model = PAM(num_q=num_q, hidden_size=hidden_size, num_attn_heads=2, method='pam')
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(checkpoint)
    model.eval()
    print("模型加载成功！")
    return model

def load_one_real_student(student_index=1, dataset_dir="datasets/ASSIST2015/"):
    """加载单个学生的真实数据"""
    try:
        with open(os.path.join(dataset_dir, "q_seqs.pkl"), "rb") as f:
            q_seqs = pickle.load(f)
        with open(os.path.join(dataset_dir, "r_seqs.pkl"), "rb") as f:
            r_seqs = pickle.load(f)
    except FileNotFoundError as e:
        print(f"错误：未找到数据文件，请检查路径: {dataset_dir}")
        print(f"当前工作目录: {os.getcwd()}")
        raise e
    
    print(f"成功加载数据集，共有 {len(q_seqs)} 个学生序列。")

    if student_index >= len(q_seqs):
        print(f"警告:student_index {student_index} 超出范围，将使用第一个学生 (index 0)。")
        student_index = 0

    raw_q_seq = q_seqs[student_index].astype(np.int64)
    raw_r_seq = r_seqs[student_index].astype(np.int64)
    
    seq_len = len(raw_q_seq)
    print(f"学生 {student_index} 的序列长度: {seq_len}")
    print(f"题目序列: {raw_q_seq}")
    print(f"答题结果: {raw_r_seq}")
    print(f"题目ID范围: [{raw_q_seq.min()}, {raw_q_seq.max()}]") 
    
    q_tensor = torch.from_numpy(raw_q_seq).unsqueeze(0).long()
    r_tensor = torch.from_numpy(raw_r_seq).unsqueeze(0).long()
    
    return q_tensor, r_tensor, raw_q_seq, raw_r_seq

def prepare_prediction_target(q_seq, r_seq):
    """准备预测目标"""
    hist_len = len(q_seq) - 1
    hist_q = q_seq[:hist_len]
    hist_r = r_seq[:hist_len]
    target_q = q_seq[-1]
    target_r = r_seq[-1]
    print(f"\n序列分割: 使用前 {hist_len} 步预测第 {hist_len+1} 步")
    print(f"预测目标: 知识点 {target_q}, 真实答案 {target_r}")
    
    hist_q_tensor = torch.from_numpy(hist_q).unsqueeze(0).long()
    hist_r_tensor = torch.from_numpy(hist_r).unsqueeze(0).long()
    target_r_tensor = torch.tensor([float(target_r)])
    
    return hist_q_tensor, hist_r_tensor, target_q, target_r_tensor

class CounterfactualExplainer:
    """反事实解释器：通过扰动观察预测变化"""
    
    def __init__(self, pam_model):
        self.pam_model = pam_model
        self.original_A = pam_model.A.data.clone()
    
    def generate_counterfactuals(self, q_seq, r_seq, target_idx, num_cf=5):
        """
        🔥 核心修改：按【知识点】整体干预
        把该知识点所有答题 全部设为对 (1)，代表“完全掌握该知识点”
        """
        cf_results = []
        seq_len = q_seq.shape[1]
        
        # 获取原始预测
        with torch.no_grad():
            original_pred, _ = self.pam_model(q_seq, r_seq)
            original_prob = original_pred[target_idx, -1].item()
        
       
        unique_concepts = torch.unique(q_seq[0])  # 去重知识点
        
        for concept in unique_concepts:
            c = concept.item()
            # 找到该知识点所有出现的位置
            positions = (q_seq[0] == c).nonzero(as_tuple=True)[0]
            
            if len(positions) == 0:
                continue
            
            cf_q = q_seq.clone()
            cf_r = r_seq.clone()
            for pos in positions:
                cf_r[0, pos] = 1-cf_r[0,pos]  # 全对
            
            with torch.no_grad():
                cf_pred, _ = self.pam_model(cf_q, cf_r)
                cf_prob = cf_pred[target_idx, -1].item()
            
            # 预测变化越大，说明该知识点越关键
            change = abs(cf_prob - original_prob)
            
            cf_results.append({
                'type': 'concept_mastery',  # 类型改名：知识点掌握
                'concept': c,               # 影响的知识点
                'positions': positions.tolist(),
                'original_prob': original_prob,
                'cf_prob': cf_prob,
                'change': change
            })

        # 按影响大小排序
        cf_results.sort(key=lambda x: x['change'], reverse=True)

        edge_changes = []
        for src in range(self.original_A.shape[0]):
            if src == target_idx:
                continue
            else:
                perturbed_A = self.original_A.clone().detach()
                perturbed_A[src, target_idx] = 0.0
                
                with torch.no_grad():
                    cf_pred, _ = self.pam_model(q_seq, r_seq,perturbed_A)
                    cf_prob = cf_pred[target_idx, -1].item()
                
                edge_changes.append({
                    'type': 'edge_removal',
                    'source': src,
                    'target': target_idx,
                    'original_strength': self.original_A[src, target_idx].item(),
                    'original_prob': original_prob,
                    'cf_prob': cf_prob,
                    'change': abs(cf_prob - original_prob)
                })
        
        edge_changes.sort(key=lambda x: x['change'], reverse=True)
        cf_results.extend(edge_changes[:num_cf])
        
        return cf_results
    
    def explain(self, q_tensor, r_tensor, target_idx,random_change):
        """生成反事实解释"""
        cf_results = self.generate_counterfactuals(q_tensor, r_tensor, target_idx)
        concept_results = [cf for cf in cf_results if cf['type'] == 'concept_mastery']
        edge_results = [cf for cf in cf_results if cf['type'] == 'edge_removal']
        
        concept_results.sort(key=lambda x: x['change'], reverse=True)
        edge_results.sort(key=lambda x: x['change'], reverse=True)
        
        top_concepts = [cf for cf in concept_results if cf['change'] > random_change]
        top_edges = [cf for cf in edge_results if cf['change'] > random_change]

        explanation = {
            'target_idx': target_idx,
            'counterfactuals': cf_results,
            'top_concepts': top_concepts,
            'top_edges': top_edges,
            'most_influential_concept': top_concepts[0] if top_concepts else None,
            'most_influential_edge': top_edges[0] if top_edges else None,
            'avg_change': np.mean([cf['change'] for cf in cf_results]) if cf_results else 0.0
        }
        
        return explanation

    
    def find_key_path(self, explanation, q_tensor, r_tensor, target_idx, num_q,random_change,prob):
        A = self.original_A.detach().cpu().numpy()
        changes = []
        three_hop_paths = []
        large_change = []
        valid_paths = []
        global_all_2hop = []  # 所有双跳
        global_all_3hop = []  # 所有三跳
        A_abs = np.abs(A)
        threshold = np.percentile(A_abs, 60)
        print(f"当前矩阵60%位置的值为：{threshold:.4f}")
        mask = A >= threshold
        step_rev_nodes = np.where(mask[:, target_idx])[0]
        
    
        for i, cf in enumerate(explanation['counterfactuals']):
            if cf['type'] == 'concept_mastery':
                # 🔥 现在是知识点级，直接拿到关键知识点
                qi = cf['concept']
                influence_score = cf['change']
                if influence_score < random_change:
                    continue  
                changes = []          # 双跳路径清空
                large_change = []     # 有效双跳清空
                three_hop_paths = []  # 三跳路径清空
                valid_paths = []      # 有效三跳清空 

                print(f"\n======== 关键前置知识点：{qi} ========")
                print(f"掌握该知识点对预测的影响强度: {influence_score:.4f}")
                if qi == target_idx:
                    print(f"当前知识点即为目标知识点")
                    continue
                else:   
                    step1_nodes = np.where(mask[qi])[0]           
                    
                    
                    for mid_idx in range(num_q):
                        if mid_idx == target_idx or mid_idx == qi:
                           continue
                        
                        # 双跳路径：qi → mid → target
                        perturbed_A = self.original_A.clone()
                        perturbed_A[qi, mid_idx] = 0.0
                        perturbed_A[mid_idx, target_idx] = 0.0 
                        
                        with torch.no_grad():
                            cf_pred, _ = self.pam_model(q_tensor, r_tensor, perturbed_A)
                            cf_prob = cf_pred[target_idx, -1].item()
                        effect = abs(cf_prob - cf['original_prob']) 
                        
                        change = effect
                        changes.append({
                            'source': qi,
                            'middle': mid_idx,
                            'target': target_idx,
                            'influence': change
                        })
                        if effect > random_change:
                           global_all_2hop.append({
                            'source': qi,
                            'middle': mid_idx,
                            'target': target_idx,
                            'influence': change
                           })

                    for a in step1_nodes:
                       if a in (qi, target_idx):
                          continue
                        # a 的强邻居
                       step2_nodes = np.where(mask[a])[0]
                       for b in step2_nodes:
                           if b in (qi, a, target_idx):
                              continue
                           if b not in step_rev_nodes:
                              continue
                           perturbed_A = self.original_A.clone() 

                           perturbed_A[qi, a] = 0.0
                           perturbed_A[a, b] = 0.0 
                           perturbed_A[b,target_idx] =0.0

                           with torch.no_grad():
                                cf_pred, _ = self.pam_model(q_tensor, r_tensor, perturbed_A)
                                cf_prob = cf_pred[target_idx, -1].item()

                           effect = abs(cf_prob - cf['original_prob']) 
                           three_hop_paths.append({
                             "source": qi,
                             "p1": a,
                             "p2": b,
                             "target": target_idx,
                             "influence": float(effect)
                            })
                           if effect > random_change:
                               global_all_3hop.append({
                            "source": qi,
                             "p1": a,
                             "p2": b,
                             "target": target_idx,
                             "influence": float(effect)
                               
                               })


                    # 排序取最强
                    changes.sort(key=lambda x: x['influence'], reverse=True)
                    three_hop_paths.sort(key=lambda x: x['influence'], reverse=True)
                    valid_paths = [p for p in three_hop_paths if p['influence'] > random_change]
                    large_change = [cf for cf in changes if cf['influence'] > random_change]
                    if len(large_change) > 0:
                        print(f"当前路径数量：{len(large_change)}")
                        for i, path in enumerate(large_change, 1):
                           print(f"✅ 第{i}条双跳路径：{path['source']} → {path['middle']} → {path['target']}")
                           print(f"   路径影响强度: {path['influence']:.4f} | 变化比例：{(path['influence']/prob):.2%}")
                    else:
                        print("❌ 未找到有效路径")
                    
                    if valid_paths:
                        print(f"✅ 有效三跳路径：{len(valid_paths)} 条")
                        for j, p in enumerate(valid_paths[:10], 1):  # 最多显示10条，避免刷屏
                            print(f"  {j}. {p['source']} → {p['p1']} → {p['p2']} → {p['target']}  | 强度: {p['influence']:.4f} | 变化比例：{(p['influence']/prob):.2%}")
                    else:
                        print("❌ 未找到有效三跳路径")

        return global_all_2hop,global_all_3hop
                

    def aggregate_paths_to_subgraph(self,q_seq,r_seq,explanation,top_concept_paths, top_three_paths, target_q,pred):
   
        node_set = set()
        edge_set = set()
        perturbed_A = self.original_A.clone().detach()

        for edge in explanation['top_edges']:
            s,t = edge['source'],edge['target']
            node_set.update([s,t])
            edge_set.add((s,t))

        # 加入双跳路径
        for path in top_concept_paths:
            s, m, t = path['source'], path['middle'], path['target']
            node_set.update([s, m, t])
            edge_set.add((s, m))
            edge_set.add((m, t))

    # 加入三跳路径
        for path in top_three_paths:
            s, a, b, t = path['source'], path['p1'], path['p2'], path['target']
            node_set.update([s, a, b, t])
            edge_set.add((s, a))
            edge_set.add((a, b))
            edge_set.add((b, t))
          

        node_list = sorted(list(node_set))
        edge_list = list(edge_set)

        for (u, v) in edge_list:
           perturbed_A[u, v] = 0.0
        
        with torch.no_grad():
            cf_pred, _ = self.pam_model(q_seq, r_seq, perturbed_A)
            cf_prob = cf_pred[target_q, -1].item()
        
        total_influence = abs(pred - cf_prob)/pred

        print("\n")
        print(f"当前子图有{len(node_list)}个节点")
        print(f"当前子图有{len(edge_list)}条边")
        print(f"当前子图的边为：{edge_list}")
        print(f"当前子图预测影响为 {cf_prob:.4f} ,原预测值 {pred:.4f} ,影响比例 {total_influence:.2%}")
        print("\n")
    
        return {
            'nodes': node_list,
            'edges': edge_list,
            'total_influence': total_influence,
            'node_count': len(node_list),
            'edge_count': len(edge_list)
        }
    
    def gradient_explain_single(self, hist_q_tensor, hist_r_tensor, target_q):
        """
        梯度解释函数：
        输入：模型、学生历史序列、目标知识点ID
        输出：按梯度重要性排序的 知识点依赖边 (s->t)
        """
        self.pam_model.train()  # 必须打开才能计算梯度
        self.pam_model.zero_grad()

        # 前向传播
        pred, _ = self.pam_model(hist_q_tensor, hist_r_tensor)
        target_score = pred[target_q, -1]  # 取目标知识点的预测分数

        # 反向传播：对 A（知识点依赖矩阵）求导
        target_score.backward(retain_graph=True)

        # 拿到 A 的梯度
        grad_A = self.pam_model.A.grad.clone().detach().cpu().numpy()

        # 取梯度绝对值 = 重要程度
        grad_abs = np.abs(grad_A)

        edge_grad = []
        num_skills = grad_A.shape[0]

        for s in range(num_skills):
            for t in range(num_skills):
                if s == t:
                    continue
                edge_grad.append({
                'source': s,
                'target': t,
                'grad': grad_A[s, t],
                'grad_abs': grad_abs[s, t]
            })

        # 按重要性从大到小排序
        edge_grad.sort(key=lambda x: x['grad_abs'], reverse=True)
        
        self.pam_model.eval()  # 恢复 eval

        return edge_grad


    def gradient_baseline_attack(self, hist_q_tensor, hist_r_tensor, target_q,topk=20):
        """
         梯度基线：取 Top-K 重要边 → 扰动 → 看预测下降
         和你的方法做公平对比
        """
        # 1. 获得梯度排序边
        edge_grad = self.gradient_explain_single(hist_q_tensor, hist_r_tensor, target_q)
        top_edges = edge_grad[:topk]

        # 2. 原始预测
        self.pam_model.eval()
        with torch.no_grad():
            original_pred, _ = self.pam_model(hist_q_tensor, hist_r_tensor)
            original_prob = original_pred[target_q, -1].item()

    # 3. 构造扰动矩阵
        perturbed_A = self.original_A.clone().detach()
        for e in top_edges:
            s = e['source']
            t = e['target']
            perturbed_A[s, t] = 0.0  # 把梯度最重要的边删掉

    # 4. 扰动后预测
        with torch.no_grad():
            new_pred, _ = self.pam_model(hist_q_tensor, hist_r_tensor, perturbed_A)
            new_prob = new_pred[target_q, -1].item()

    # 5. 计算影响
        influence = abs(new_prob - original_prob)
        relative_influence = influence / original_prob if original_prob > 1e-8 else 0.0

        return {
        'original_prob': original_prob,
        'new_prob': new_prob,
        'influence': influence,
        'relative_influence': relative_influence,
        'top_edges': top_edges
    }

    





def random_baseline_effect(model, q_seq, r_seq, target_idx, num_trials=100):
        seq_len = q_seq.shape[1]
        if seq_len < 1:
            return 0.0, 0.0
        if seq_len < 25:
            max_positions = 1
        elif seq_len < 50:
            max_positions = 2
        else:
            max_positions = min(math.floor(0.03 * seq_len), 5)
    
        original_pred, _ = model(q_seq, r_seq)
        original_prob = original_pred[target_idx, -1].item()  
    
        changes = []
        for _ in range(num_trials):
        # 随机选择 1~3 个位置
            num_positions = random.randint(1, max_positions)
            positions = random.sample(range(q_seq.shape[1]), num_positions)
            cf_r = r_seq.clone()
            for pos in positions:
                cf_r[0, pos] = 1 - cf_r[0, pos]  # 随机翻转
            with torch.no_grad():
                cf_pred, _ = model(q_seq, cf_r)
                cf_prob = cf_pred[target_idx, -1].item()
            changes.append(abs(cf_prob - original_prob))
    
        return np.mean(changes), np.std(changes)


def compare_random_student(model,student_num,dataset_dir = "datasets/ASSIST2015/"):
    with open(os.path.join(dataset_dir, "q_seqs.pkl"), "rb") as f:
        q_seqs = pickle.load(f)
    total_students = len(q_seqs)
    if student_num > total_students:
        print(f"请求学生数 {student_num} 超过总数 {total_students}，使用全部学生")
        student_num = total_students
    student_ids = random.sample(range(total_students), student_num)

    random_changes = []   # 存储每个学生的随机基线变化均值
    cf_changes = []       # 存储每个学生的反事实知识点 Top1 变化
    i= 0

    for sid in student_ids:
        print(f"开始第{i+1}个学生的实验")
        i = i+1
        # 加载该学生的完整序列
        q_tensor, r_tensor, raw_q_seq, raw_r_seq = load_one_real_student(sid, dataset_dir)
        # 准备历史序列和目标知识点（用前 n-1 步预测第 n 步）
        seq_len = q_tensor.shape[1]
        if len(raw_q_seq) < 2:
            continue  # 序列太短，跳过
        hist_q = raw_q_seq[:-1]
        hist_r = raw_r_seq[:-1]
        target_q = raw_q_seq[-1]
        hist_q_tensor = torch.tensor(hist_q).unsqueeze(0).long()
        hist_r_tensor = torch.tensor(hist_r).unsqueeze(0).long()

        # 随机基线
        rand_mean, _ = random_baseline_effect(model, hist_q_tensor, hist_r_tensor, target_q, num_trials=100)
        random_changes.append(rand_mean)

        # 反事实知识点 Top1 干预
        explainer = CounterfactualExplainer(model)
        cf_results = explainer.generate_counterfactuals(hist_q_tensor, hist_r_tensor, target_q)
        # 提取知识点级干预的变化值（已经按 change 降序排序）
        concept_changes = [cf['change'] for cf in cf_results if cf['type'] == 'concept_mastery']
        if concept_changes:
            cf_changes.append(concept_changes[0])  # Top1
        else:
            cf_changes.append(0.0)  # 没有出现过知识点？实际上总会有的

    # 转换为 numpy 数组便于统计
    random_arr = np.array(random_changes)
    cf_arr = np.array(cf_changes)

    # 配对 t 检验
    t_stat, p_value = stats.ttest_rel(cf_arr, random_arr)

    # 打印结果
    print("\n========== 批量实验结果（{}个学生）==========".format(len(random_changes)))
    print(f"随机基线变化：均值={np.mean(random_arr):.6f}, 标准差={np.std(random_arr):.6f}")
    print(f"反事实知识点Top1变化：均值={np.mean(cf_arr):.6f}, 标准差={np.std(cf_arr):.6f}")
    print(f"配对 t 检验：t = {t_stat:.4f}, p = {p_value:.6f}")
    if p_value < 0.05:
        print("结论：反事实干预引起的预测变化显著大于随机基线（p < 0.05）")
    else:
        print("结论：两者差异不显著")

    return random_changes, cf_changes, t_stat, p_value

def  evaluate_explanation(model,student_num,dataset_dir = "datasets/ASSIST2015/"):
    with open(os.path.join(dataset_dir, "q_seqs.pkl"), "rb") as f:
        q_seqs = pickle.load(f)
    total_students = len(q_seqs)
    if student_num > total_students:
        print(f"请求学生数 {student_num} 超过总数 {total_students}，使用全部学生")
        student_num = total_students
    student_ids = random.sample(range(total_students), student_num)
    ckpt_path = os.path.join('ckpts', 'gkt', 'ASSIST2015', 'model.ckpt')
    pam_model = load_trained_model(ckpt_path, 100, 30)
    i= 0
    count = 0
    sum = 0
    total = 0
    total_nodes = 0
    total_edges = 0
    total_relative = 0
    grad_sum = 0

    for sid in student_ids:
        print(f"开始第{i+1}个学生的实验")
        i = i+1
        # 加载该学生的完整序列
        q_tensor, r_tensor, raw_q_seq, raw_r_seq = load_one_real_student(sid, dataset_dir)
        # 准备历史序列和目标知识点（用前 n-1 步预测第 n 步）
        seq_len = q_tensor.shape[1]
        if len(raw_q_seq) < 10:
            continue  # 序列太短，跳过
        hist_q = raw_q_seq[:-1]
        hist_r = raw_r_seq[:-1]
        hist_q_tensor = torch.tensor(hist_q).unsqueeze(0).long()
        hist_r_tensor = torch.tensor(hist_r).unsqueeze(0).long()
        with torch.no_grad():
                y_pred, _ = pam_model(hist_q_tensor, hist_r_tensor)
                next_step_pred = y_pred[:, -1]
                next_step_pred_np = next_step_pred.cpu().numpy()
        #目标知识点序号
        q_id = random.sample(range(100),5)
        for q in q_id:
             explainer = CounterfactualExplainer(model)
             change, _ = random_baseline_effect(model, hist_q_tensor, hist_r_tensor, q, num_trials=100)
             print(f"当前题目id为{q},当前随机值{change:.4f}")
             explanation = explainer.explain(hist_q_tensor,hist_r_tensor,q,change)
             prob = next_step_pred_np[q]
             two,three=explainer.find_key_path(explanation,hist_q_tensor,hist_r_tensor,q,100,change,prob)
             graph = explainer.aggregate_paths_to_subgraph(hist_q_tensor,hist_r_tensor,explanation,two,three,q,prob)
             cnt = graph['node_count']
             edge = graph['edge_count']
             grad = explainer.gradient_baseline_attack(hist_q_tensor,hist_r_tensor,q,edge)
             print(f"当前梯度基线预测影响为{grad['relative_influence']:.2%}\n")
             if cnt == 0:
                 sum+=1
                 continue
             else:
                 sum+=1
                 count +=1
                 influnece = graph['total_influence']
                 total += influnece
                 total_nodes += graph['node_count']
                 total_edges += graph['edge_count']
                 relative = grad['relative_influence']/graph['total_influence']
                 total_relative += relative
                 grad_sum += grad['relative_influence']

    average_relative = total_relative/count
    average = total/count
    percentage = count/sum
    avg_nodes = total_nodes / count
    avg_edges = total_edges / count
    avg_grad = grad_sum/ count

    print(f"非空白子图占比{percentage:.2%}")
    print(f"子图预测平均解释效果{average:.2%}")
    print(f"子图平均节点数{avg_nodes:.2f}")
    print(f"子图平均边数{avg_edges:.2f}")     
    print(f"平均与梯度基线对比值为{average_relative:.2f}")  
    print(f"平均梯度基线解释效果为{avg_grad:.2%}")
        

def compare_random_struct(model, edges, student_num, dataset_dir="datasets/ASSIST2015/"):
    with open(os.path.join(dataset_dir, "q_seqs.pkl"), "rb") as f:
        q_seqs = pickle.load(f)

    total_students = len(q_seqs)
    if student_num > total_students:
        print(f"请求学生数 {student_num} 超过总数 {total_students}，使用全部学生")
        student_num = total_students

    student_ids = random.sample(range(total_students), student_num)
    ckpt_path = os.path.join('ckpts', 'gkt', 'ASSIST2015', 'model.ckpt')
    pam_model = load_trained_model(ckpt_path, 100, 30)
    
    total_change = 0.0  # 总变化量
    valid_count = 0      # 统计有效计算次数（防止除以0）

    for idx, sid in enumerate(student_ids):
        print(f"开始第 {idx+1} 个学生的实验")
        
        # 加载学生序列
        q_tensor, r_tensor, raw_q_seq, raw_r_seq = load_one_real_student(sid, dataset_dir)
        if len(raw_q_seq) < 10:
            continue  # 跳过短序列
        
        hist_q = raw_q_seq[:-1]
        hist_r = raw_r_seq[:-1]
        hist_q_tensor = torch.tensor(hist_q).unsqueeze(0).long()
        hist_r_tensor = torch.tensor(hist_r).unsqueeze(0).long()

        # ===================== 原始预测 =====================
        with torch.no_grad():
            y_pred, _ = pam_model(hist_q_tensor, hist_r_tensor)
            original_pred = y_pred[:, -1].clone()  # 最后一步预测
            original_np = original_pred.cpu().numpy()

        # ===================== 随机扰动 边 =====================
        num_skills = 100
        A_perturbed = pam_model.A.clone()  # 复制矩阵，不污染原模型
        
        # 核心：随机选 edges 条边，置0
        selected_edges = []
        for _ in range(edges):
            u = random.randint(0, num_skills - 1)
            v = random.randint(0, num_skills - 1)
            selected_edges.append((u, v))
            A_perturbed[u, v] = 0.0

        # ===================== 扰动后预测 =====================
        with torch.no_grad():
            y_pred_new, _ = pam_model(hist_q_tensor, hist_r_tensor, A_perturbed)
            new_pred = y_pred_new[:, -1]
            new_np = new_pred.cpu().numpy()

        # ===================== 计算5个随机知识点的相对变化 =====================
        q_ids = random.sample(range(100), 5)  # 随机选5个知识点评估
        for q in q_ids:
            ori = original_np[q]
            new = new_np[q]
            if ori < 1e-8:  # 防止除以0
                continue
            relative_change = abs(new - ori) / ori
            total_change += relative_change
            valid_count += 1

    # ===================== 最终平均 =====================
    if valid_count == 0:
        mean_change = 0.0
    else:
        mean_change = total_change / valid_count

    print(f"扰动 {edges} 条边后，预测概率平均相对变化: {mean_change:.2%}")
    return mean_change


def single_struct(model, student_num, dataset_dir="datasets/ASSIST2015/"):
    with open(os.path.join(dataset_dir, "q_seqs.pkl"), "rb") as f:
        q_seqs = pickle.load(f)

    total_students = len(q_seqs)
    if student_num > total_students:
        print(f"请求学生数 {student_num} 超过总数 {total_students}，使用全部学生")
        student_num = total_students

    student_ids = random.sample(range(total_students), student_num)
    ckpt_path = os.path.join('ckpts', 'gkt', 'ASSIST2015', 'model.ckpt')
    pam_model = load_trained_model(ckpt_path, 100, 30)
    
    # 初始化统计
    count = 0
    total = 0.0

    # ===================== 只初始化一次 explainer（优化） =====================
    explainer = CounterfactualExplainer(model)

    for idx, sid in enumerate(student_ids):
        print(f"开始第 {idx+1} 个学生的实验")
        
        # 加载学生序列
        q_tensor, r_tensor, raw_q_seq, raw_r_seq = load_one_real_student(sid, dataset_dir)
        if len(raw_q_seq) < 10:
            continue  # 跳过短序列
        
        hist_q = raw_q_seq[:-1]
        hist_r = raw_r_seq[:-1]
        hist_q_tensor = torch.tensor(hist_q).unsqueeze(0).long()
        hist_r_tensor = torch.tensor(hist_r).unsqueeze(0).long()

        # 原始预测
        with torch.no_grad():
            y_pred, _ = pam_model(hist_q_tensor, hist_r_tensor)
            original_pred = y_pred[:, -1].clone()
            original_np = original_pred.cpu().numpy()
          
        # 随机选 5 个知识点
        q_ids = random.sample(range(100), 5)
        for q in q_ids:
            original_prob = original_np[q]
            
            # 防止除以 0
            if original_prob < 1e-8:
                continue
            
            # 计算随机基线
            change, _ = random_baseline_effect(model, hist_q_tensor, hist_r_tensor, q, num_trials=100)
            print(f"当前题目id为 {q}, 当前随机值 {change:.4f}")
            
            # 解释
            explanation = explainer.explain(hist_q_tensor, hist_r_tensor, q, change)
            
            # ===================== 安全取最大边（修复） =====================
            top_edges = explanation.get('top_edges', [])
            if len(top_edges) > 0:
                max_cf = top_edges[0]  # 已经排好序，第一个就是最大
                # 统计
                count += 1
                ratio = max_cf['change'] / original_prob
                total += ratio
                print(f"→ 最大影响边变化比例: {ratio:.2%}")

    # 计算平均
    if count == 0:
        mean = 0.0
    else:
        mean = total / count

    print(f"\n当前单结构随机扰动效果平均值为 {mean:.2%}")
    return mean




def main():
    ckpt_path = os.path.join('ckpts', 'gkt', 'ASSIST2015', 'model.ckpt')
    dataset = ASSIST2015(None)
    num_q = dataset.num_q
    your_hidden_size = 30
    pam_model = load_trained_model(ckpt_path, num_q, your_hidden_size)
    A=pam_model.A
    q_tensor, r_tensor, raw_q_seq, raw_r_seq = load_one_real_student(student_index=4769)
    
    hist_q_tensor, hist_r_tensor, target_q, target_r = prepare_prediction_target(raw_q_seq, raw_r_seq)

    print("\n" + "="*60)
    print("模型对下一题各知识点的预测概况")
    print("="*60)
    
    with torch.no_grad():
        y_pred, _ = pam_model(hist_q_tensor, hist_r_tensor)
        next_step_pred = y_pred[:, -1]
        next_step_pred_np = next_step_pred.cpu().numpy()
        
        sorted_indices = np.argsort(next_step_pred_np)[::-1]
        
        print(f"当前学生历史序列长度: {hist_q_tensor.shape[1]}")
        print("-" * 50)
        for i, skill_idx in enumerate(sorted_indices[:100]):
            prob = next_step_pred_np[skill_idx]
            print(f"  {i+1:2d}. 知识点 {skill_idx:3d}: {prob:.4f}")

    print("\n" + "="*60)
    print("交互式解释器")
    print("="*60)
    
    selected_skill = target_q
    
    user_input = input(f"是否解释对知识点 {target_q} 的预测? (按Enter使用默认, 或输入其他知识点ID): ").strip()
    
    if user_input:
        try:
            selected_skill = int(user_input)
            if selected_skill < 0 or selected_skill >= num_q:
                print(f"警告: 知识点ID {selected_skill} 超出范围 [0, {num_q-1}]，将使用默认值 {target_q}。")
                selected_skill = target_q
        except ValueError:
            print(f"输入 '{user_input}' 不是有效的整数，将使用默认值 {target_q}。")
            selected_skill = target_q
    else:
        print(f"使用默认目标知识点: {target_q}")
    
    selected_prob = next_step_pred_np[selected_skill]
    print(f"\n对知识点 {selected_skill} 的预测正确概率: {selected_prob:.4f}")

    explainer = CounterfactualExplainer(pam_model)
    change , std = random_baseline_effect(pam_model,q_tensor,r_tensor,selected_skill)
    print(f"随机样本平均值为：{change:4f}，标准差为：{std:4f}")

    counterfactual_explanation = explainer.explain(hist_q_tensor, hist_r_tensor, selected_skill,change)

    print(f"\n反事实解释结果 (目标知识点 {selected_skill}):")
    print("-" * 60)
    print("【知识点级干预 】")
    for i, cf in enumerate(counterfactual_explanation['top_concepts']):
        print(f"{i+1}. 知识点 {cf['concept']}: 全部答题翻转 → 概率变化 {cf['change']:.4f} | 变化比例：{(cf['change']/selected_prob):.2%}")
    print("\n【结构边干预】")
    for i, cf in enumerate(counterfactual_explanation['top_edges']):
        print(f"{i+1}. 删除边 {cf['source']}→{cf['target']} (原强度 {cf['original_strength']:.3f}) → 概率变化 {cf['change']:.4f} | 变化比例{(cf['change']/selected_prob):.2%}")

    if counterfactual_explanation['most_influential_concept']:
        print(f"\n最关键知识点：{counterfactual_explanation['most_influential_concept']['concept']}")
    if counterfactual_explanation['most_influential_edge']:
        print(f"最关键结构边：{counterfactual_explanation['most_influential_edge']['source']}→{counterfactual_explanation['most_influential_edge']['target']}")
        
    top_two,top_three  = explainer.find_key_path(counterfactual_explanation, hist_q_tensor, hist_r_tensor, selected_skill, num_q,change,selected_prob)
    subgraph = explainer.aggregate_paths_to_subgraph(hist_q_tensor,hist_r_tensor,counterfactual_explanation,top_two,top_three,selected_skill,selected_prob)
    edges_count = subgraph['edge_count']
    # ======================== 调用梯度方法 ========================
    print("\n" + "="*60)
    print("梯度方法解释（基线）")
    print("="*60)

    # 直接用你现有的变量
    grad_result = explainer.gradient_baseline_attack(
    hist_q_tensor,
    hist_r_tensor,
    selected_skill,
    topk=edges_count  # 取20条重要边，和你的方法保持一致
)

    print(f"原始预测概率: {grad_result['original_prob']:.4f}")
    print(f"梯度{edges_count}边扰动后: {grad_result['new_prob']:.4f}")
    print(f"绝对影响: {grad_result['influence']:.4f}")
    print(f"相对影响比例: {grad_result['relative_influence']:.2%}")

    print(f"\n梯度选出的{edges_count}重要边：")
    for i, e in enumerate(grad_result['top_edges'][:edges_count], 1):
        print(f"{i:2d}. {e['source']:3d} → {e['target']:3d} | 梯度绝对值: {e['grad_abs']:.6f}")
    

if __name__ == "__main__":
    main()