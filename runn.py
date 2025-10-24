import os
os.environ["CUDA_VISIBLE_DEVICES"] = '0'
import torch
import torch.nn as nn
from peft import LoraConfig, prepare_model_for_kbit_training, PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    AutoConfig,
)
from trl import SFTTrainer, SFTConfig
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from tqdm import tqdm
import wandb
from transformers.models.llama.modeling_llama import LlamaDecoderLayer
from torch.utils.data.distributed import DistributedSampler

from coconut import Coconut
from dataprocess import *

from copy import copy
import itertools
import sys
import yaml
import json
import gc
import argparse
import functools
import pickle
from utils.predefine import Config, set_seed
from utils.feedback import virturalhome_feedback
import shutil
from evolving_graph.test import exec_item
import random

class CustTrainer(SFTTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
    def get_train_dataloader(self):
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")
        
        # 获取训练数据集
        train_dataset = self.train_dataset
        data_collator = self.data_collator

        train_dataloader = torch.utils.data.DataLoader(
                train_dataset,
                num_workers=10,
                shuffle=False,
                pin_memory=True,
                batch_size=self.args.per_device_train_batch_size,
                collate_fn=data_collator,
            )

        return train_dataloader

def finetune(configs, tokenizer, model_path, save_path, lora_path, training_data):
    # init the model
    
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=quant_config,
        attn_implementation='flash_attention_2',
        device_map={"": 0},
        trust_remote_code=True
    )
    # model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True)
    model_config = AutoConfig.from_pretrained(model_path)
        
    latent_id = tokenizer.convert_tokens_to_ids("<|latent|>")
    start_id = tokenizer.convert_tokens_to_ids("<|start-latent|>")
    end_id = tokenizer.convert_tokens_to_ids("<|end-latent|>")

    if not configs.no_thoughts:
        # if we need new tokens, initialize their embeddings and lm heads
        model.resize_token_embeddings(len(tokenizer))
        embeddings = model.get_input_embeddings()
        target_id = tokenizer.convert_tokens_to_ids("<<")
        # initialize the new token embeddings with a known token
        # it helps stablize the training
        for token_id in [latent_id, start_id, end_id]:
            target_embedding = embeddings.weight.data[token_id]
            embeddings.weight.data[token_id] = target_embedding
            # The input embeddings and lm heads are tied in GPT2. So the code below is not necessary
            lm_head = model.lm_head
            lm_head.weight.data[token_id] = lm_head.weight.data[target_id]
    gc.collect()
    torch.cuda.empty_cache()
    if configs.no_thoughts:
        configs.c_thought = 0
        configs.coconut = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    # model = prepare_model_for_kbit_training(model)
    if configs.coconut:
        model = Coconut(model, model_config, latent_id, start_id, end_id, tokenizer.eos_token_id)

    # model.base_causallm.config.use_cache = False
    model = model.to(0)
    print("model_structure:\n",model)
    
    # LoRA Config
    peft_config = LoraConfig(
        lora_alpha=16,
        lora_dropout=0.1,
        r=8,
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    # Training Params
    training_params = SFTConfig(
        output_dir=configs.cache_path,
        num_train_epochs=1,
        per_device_train_batch_size=configs.batch_size_training,
        gradient_accumulation_steps=configs.gradient_accumulation_steps,
        optim="sgd",
        save_steps=configs.save_step,
        logging_steps=25,
        learning_rate=2e-4,
        weight_decay=0.001,
        fp16=True,
        bf16=False,
        max_grad_norm=0.3,
        max_steps=-1,
        warmup_ratio=0.03,
        group_by_length=True,
        lr_scheduler_type="constant",
        report_to="none",
        max_seq_length=configs.max_seq_length
    )
    
    collator = MyCollator(tokenizer, latent_id=latent_id, label_pad_token_id=-100)
    
    llama_fine_tuning = CustTrainer(
        model=model,
        data_collator=collator,
        train_dataset=training_data,
        peft_config=peft_config,
        tokenizer=tokenizer,
        args=training_params,
    )

    # Training
    llama_fine_tuning.train()
    llama_fine_tuning.model.save_pretrained(lora_path)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        low_cpu_mem_usage=True,
        return_dict=True,
        torch_dtype=torch.float16,
        device_map={"": 0},
        trust_remote_code=True
    )
    llama_model = PeftModel.from_pretrained(base_model, lora_path)
    llama_model = llama_model.merge_and_unload()
    llama_model.save_pretrained(save_path)
    
    # Merge model
    print(f'merging {lora_path} into {model_path} and saving in {save_path}......')
    
    del model
    del llama_fine_tuning
    
    gc.collect()
    gc.collect()
    
    # remove mid model
    if str(model_path) != str(configs.model_path) and os.path.exists(model_path):
        shutil.rmtree(model_path) #删除中间模型
        shutil.rmtree(lora_path)
    shutil.rmtree(configs.cache_path)
    
def generate(configs, tokenizer, model_path, scheduled_stage, wandb_run):
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )
    # breakpoint()
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=quant_config,
        attn_implementation='flash_attention_2',
        device_map={"": 0},
        trust_remote_code=True
    )
    # model = AutoModelForCausalLM.from_pretrained(model_path, device_map={"": 0}, trust_remote_code=True)
    model_config = AutoConfig.from_pretrained(model_path)
    latent_id = tokenizer.convert_tokens_to_ids("<|latent|>")
    start_id = tokenizer.convert_tokens_to_ids("<|start-latent|>")
    end_id = tokenizer.convert_tokens_to_ids("<|end-latent|>")

    if not configs.no_thoughts:
        # if we need new tokens, initialize their embeddings and lm heads
        model.resize_token_embeddings(len(tokenizer))
        embeddings = model.get_input_embeddings()
        target_id = tokenizer.convert_tokens_to_ids("<<")
        # initialize the new token embeddings with a known token
        # it helps stablize the training
        for token_id in [latent_id, start_id, end_id]:
            target_embedding = embeddings.weight.data[token_id]
            embeddings.weight.data[token_id] = target_embedding
            # The input embeddings and lm heads are tied in GPT2. So the code below is not necessary
            lm_head = model.lm_head
            lm_head.weight.data[token_id] = lm_head.weight.data[target_id]
    gc.collect()
    torch.cuda.empty_cache()
    if configs.no_thoughts:
        configs.c_thought = 0
        configs.coconut = False
        
    if configs.coconut:
        model = Coconut(model, model_config, latent_id, start_id, end_id, tokenizer.eos_token_id)
    
    collator = MyCollator(tokenizer, latent_id=latent_id, label_pad_token_id=-100)
    
    max_size = 32 if configs.debug else 100000000
    breakpoint()
    valid_data = pickle.load(open(configs.data_path,'rb'))['test_new_task'][:max_size]
    # val generation accuracy
    total_length = len(valid_data)

    pbar = tqdm(
        colour="blue", desc=f"Test Result", total=total_length, dynamic_ncols=True
    )
    Sr,Gcr = 0,0

    with torch.no_grad():
        model.eval()
        idx = 0
        k = min(configs.max_latent_stage, scheduled_stage)
        k *= configs.c_thought
        for batch in valid_data:
            step = batch["program"].split('\n')
            meta = batch['meta']
            is_end = False
            executed_actions = ''            
            next_action = ''
            generate_len = 0
            while not is_end:
                pre_action = next_action
                executed_actions = executed_actions + next_action
                success, cur_feedback = virturalhome_feedback(meta, executed_actions)
                text = batch['text_template'].format(feedback=cur_feedback,executed_program=executed_actions)
                task_tokenized = tokenizer.encode(text + "\n", add_special_tokens=True)
                                
                tokens = (
                    task_tokenized
                    + ([] if configs.no_thoughts else [start_id])
                    + [latent_id] * k
                    + ([] if configs.no_thoughts else [end_id])
                )
                
                sample = {}                
                sample["input_ids"] = torch.tensor([tokens]).to(0)
                sample["attention_mask"] = torch.tensor([[1] * len(tokens)]).to(0)
                outputs = model.generate(**sample)
                
                text_output = tokenizer.decode(outputs[0]).split('<|eot_id|><|start_header_id|>assistant<|end_header_id|>')[1]
                next_action = text_output.split("#")[-1].replace(",", "").strip()
                # next_action = next_action.split("\n")[-1]
                
                # if idx == 0:
                print(f"Question: {meta['low_inst']};\nAnswer: {batch["program"]};")
                print(f"Next_action: {next_action}")
                if next_action in "[END]" or generate_len >= 50 or pre_action == (next_action + "\n"):
                    executed_actions = executed_actions + "[END]"
                    is_end = True 
                next_action += "\n"
                if len(next_action) > 100:
                    next_action = ''
                generate_len += 1
                
            sr, gcr, edge_diff, node_diff, format_warning, error_line, exec_error \
                = exec_item(meta, executed_actions)
            Sr += sr
            Gcr += gcr
            pbar.update(1)
            pbar.set_description(f"SR: {sr}; GCR: {gcr}")
            idx += 1
            print("idx: ", idx)
        pbar.close()
    if wandb_run is not None:
        wandb_run.log({"SR": Sr / total, "GCR": Gcr / total})
    del model
    gc.collect()
    
def main():
    print("-" * 20 + "Lets begin!" + "-" * 20)
    parser = argparse.ArgumentParser(description="cocovh")
    parser.add_argument("config_file")
    args = parser.parse_args()

    # load the configuration file
    with open(args.config_file) as f:
        config_dict = yaml.safe_load(f)
        
    print("Config:", config_dict)    
    configs = Config(config_dict)
    set_seed(configs.seed)    

    # tokenizer = AutoTokenizer.from_pretrained(configs.model_path, trust_remote_code=True)
    # tokenizer.pad_token = tokenizer.eos_token
    # tokenizer.add_tokens("<|start-latent|>")
    # tokenizer.add_tokens("<|end-latent|>")
    # tokenizer.add_tokens("<|latent|>")
    # latent_id = tokenizer.convert_tokens_to_ids("<|latent|>")
    # start_id = tokenizer.convert_tokens_to_ids("<|start-latent|>")
    # end_id = tokenizer.convert_tokens_to_ids("<|end-latent|>")
    
    # process dataset
    # breakpoint()
    # max_size = 50 if configs.debug else 100000
    with open(configs.train_data_path,"rb")  as f:
        data_list = pickle.load(f)[:max_size]
        breakpoint()
    # data_list = random.sample(data_list, 1000)
    # print("len of training data: ", len(data_list))
    # keys = ['task_tokenized', 'actions_tokenized', 'answer_tokenized', 'idx']
    # base_dataset_train = Dataset.from_dict({k: [d[k] for d in data_list] for k in keys})
    # base_dataset_train = get_train_dataset(
    #     configs.data_path, tokenizer, max_size=5 if configs.debug else 100000000
    # )

    # initialize wandb
    # if not configs.debug and not configs.only_eval:
    #     wandb_run = wandb.init(project=configs.project, name=configs.name)
    #     wandb_run.config.update(configs, allow_val_change=True)
    #     text_table = wandb.Table(columns=["step", "text"])
    # else:
    wandb_run = None

    scheduled_stage = 7
    cur_model_path = "../autodl-tmp/Llama-3"
    generate(configs, tokenizer, cur_model_path, scheduled_stage, wandb_run)

    
    for epoch in range(configs.resume, configs.num_epochs):
        # Curriculum Learning dataset 
        scheduled_stage =  epoch // configs.epochs_per_stage
        # dataset_train = get_cot_latent_dataset(
        #     scheduled_stage,
        #     base_dataset_train,
        #     configs,
        #     start_id,
        #     latent_id,
        #     end_id,
        #     no_special_marker=configs.no_thoughts,
        #     shuffle=True,
        # )
        
        # print("-"*20+f"finetune_{epoch}"+"-"*20)
        # if epoch == 0:
        #     cur_model_path = configs.model_path
        # else:
        #     cur_model_path = os.path.join(configs.save_path, f"checkpoint_{epoch}")
        #     print("Load model from: ",cur_model_path)            
        # cur_save_path = os.path.join(configs.save_path, f"checkpoint_{epoch+1}")
        # cur_lora_path = os.path.join(configs.lora_path, f"{epoch+1}")
        # finetune(configs, tokenizer, cur_model_path, cur_save_path, cur_lora_path, dataset_train)
        
        # cur_model_path = cur_save_path

        # evalution
        # print("-"*20+f"evalution_{epoch}"+"-"*20)
        # if epoch % 2 == 0:
        #     generate(configs, tokenizer, cur_model_path, scheduled_stage, wandb_run)

if __name__ == "__main__":
    main()