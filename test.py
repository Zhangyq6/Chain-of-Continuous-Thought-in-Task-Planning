# import os
# from safetensors import safe_open

# cur_model_path = "../autodl-tmp/Llama-3"

# def check_safetensors_files(model_path):
#     for file in os.listdir(model_path):
#         if file.endswith('.safetensors'):
#             file_path = os.path.join(model_path, file)
#             try:
#                 with safe_open(file_path, framework="pt") as f:
#                     print(f"✓ {file} 文件有效")
#             except Exception as e:
#                 print(f"✗ {file} 文件损坏: {e}")
#                 # 删除损坏的文件
#                 os.remove(file_path)

# check_safetensors_files(cur_model_path)

import pickle
with open("runs/dataset/training_data.p","rb")  as f:
        data_list = pickle.load(f)
        print(len(data_list))
        breakpoint()