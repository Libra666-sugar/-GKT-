import torch 
from data_loaders.assist2015 import ASSIST2015
from data_loaders.assist2009 import ASSIST2009
from counterfactual import load_trained_model, compare_random_student, evaluate_explanation,compare_random_struct,single_struct

def main():
    # 加载模型
    ckpt_path = 'ckpts/gkt/ASSIST2015/model.ckpt'
    dataset = ASSIST2015(None)
    num_q = dataset.num_q
    model = load_trained_model(ckpt_path, num_q, hidden_size=30)

    # 运行批量实验（例如50个学生）
    #compare_random_student(model, student_num=50)
    
    #evaluate_explanation(model,student_num=50)

    #compare_random_struct(model,edges=30,student_num=50)

    single_struct(model,student_num=50)

if __name__ == "__main__":
    main()