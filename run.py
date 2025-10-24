import os
os.environ["CUDA_VISIBLE_DEVICES"] = '0'
import torch
import torch.nn as nn
import torch.optim as optim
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

def main():
    print("要开始了!")
    parser = argparse.ArgumentParser(description="cocovh")
    parser.add_argument("config_file")
    args = parser.parse_args()

    # load the configuration file
    with open(args.config_file) as f:
        config_dict = yaml.safe_load(f)
    print("Config:", config_dict)
    configs = Config(config_dict)
    set_seed(configs.seed)
    
    # init the model    
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )
    model_path = "../autodl-tmp/runs/checkpoint/checkpoint_4"
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=quant_config,
        attn_implementation='flash_attention_2',
        device_map={"": 0},
        trust_remote_code=True
    )

    tokenizer = AutoTokenizer.from_pretrained(configs.model_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.add_tokens("<|start-latent|>")
    tokenizer.add_tokens("<|end-latent|>")
    tokenizer.add_tokens("<|latent|>")
    latent_id = tokenizer.convert_tokens_to_ids("<|latent|>")
    start_id = tokenizer.convert_tokens_to_ids("<|start-latent|>")
    end_id = tokenizer.convert_tokens_to_ids("<|end-latent|>")
    model_config = AutoConfig.from_pretrained(configs.model_path)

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
    
    model = prepare_model_for_kbit_training(model)
    
    model.config.use_cache = False
    model.config.pretraining_tp = 1
    model = model.to(0)
    print("model_structure:\n",model)

    # initialize wandb
    if not configs.debug and not configs.only_eval:
        wandb_run = wandb.init(project=configs.project, name=configs.name)
        wandb_run.config.update(configs, allow_val_change=True)
        text_table = wandb.Table(columns=["step", "text"])
    else:
        wandb_run = None

    if configs.reset_optimizer:
        optimizer = None

    else:
        optimizer = optim.AdamW(
            parallel_model.parameters(),
            lr=configs.lr,
            weight_decay=configs.weight_decay,
        )

    best_acc = 0

    collator = MyCollator(tokenizer, latent_id=latent_id, label_pad_token_id=-100)

    # process dataset
    max_size = 50 if configs.debug else 100000000
    with open(configs.train_data_path,"rb")  as f:
        data_list = pickle.load(f)[:max_size]
    keys = ['task_tokenized', 'actions_tokenized', 'answer_tokenized', 'idx']
    base_dataset_train = Dataset.from_dict({k: [d[k] for d in data_list] for k in keys})
    # base_dataset_train = get_train_dataset(
    #     configs.data_path, tokenizer, max_size=50 if configs.debug else 100000000
    # )
    for epoch in range(configs.resume, configs.num_epochs):

        scheduled_stage =  epoch // configs.epochs_per_stage

        dataset_train = get_cot_latent_dataset(
            scheduled_stage,
            base_dataset_train,
            configs,
            start_id,
            latent_id,
            end_id,
            no_special_marker=configs.no_thoughts,
            shuffle=True,
        )

        train_dataloader = torch.utils.data.DataLoader(
            dataset_train,
            num_workers=1,
            shuffle=False,
            pin_memory=True,
            batch_size=configs.batch_size_training,
            collate_fn=collator,
        )

        if configs.reset_optimizer:
            del optimizer

            optimizer = optim.AdamW(
                model.parameters(),
                lr=configs.lr,
                weight_decay=configs.weight_decay,
            )

        model.train()

        total_length = len(train_dataloader) // configs.gradient_accumulation_steps
        pbar = tqdm(
            colour="blue",
            desc=f"Training Epoch: {epoch+1}",
            total=total_length,
            dynamic_ncols=True,
        )
        for step, batch in enumerate(train_dataloader):

            batch = {
                key: batch[key].to(0) for key in batch.keys() if key != "idx"
            }    #dict_keys(['input_ids', 'attention_mask', 'labels', 'position_ids'])
            outputs = model(**batch)                
            loss = outputs.loss / configs.gradient_accumulation_steps
            breakpoint()
            loss.backward()

            if (step + 1) % configs.gradient_accumulation_steps == 0 or step == len(
                train_dataloader
            ) - 1:
                optimizer.step()
                optimizer.zero_grad()
                pbar.update(1)

            if wandb_run:
                log_dict = {
                    "train/epoch": epoch + 1,
                    "train/step": epoch * len(train_dataloader) + step,
                    "train/loss": loss.detach().float()
                    * configs.gradient_accumulation_steps,
                }
                wandb_run.log(log_dict)

            pbar.set_description(
                f"Training Epoch: {epoch+1}/{configs.num_epochs}, batch {step}/{len(train_dataloader)} "
                f"completed (loss: {round(float(loss.detach().float() * configs.gradient_accumulation_steps), 4)}"
            )
        pbar.close()
        dist.barrier()

        if (
            not configs.save_only_improve
            and not configs.debug
            and not configs.only_eval
        ):
            states = model.state_dict()
            torch.save(
                states, os.path.join(save_dir, f"checkpoint_{epoch + 1}")
            )
            print("saving model.")

            del states
            gc.collect()
            torch.cuda.empty_cache()

        # val loss
        # total_loss = 0

        # with torch.no_grad():
        #     parallel_model.eval()
        #     for step, batch in enumerate(valid_loss_dataloader):

        #         batch = {
        #             key: batch[key].to(rank) for key in batch.keys() if key != "idx"
        #         }

        #         outputs = parallel_model(**batch)
        #         loss = outputs.loss
        #         dist.all_reduce(loss, op=dist.ReduceOp.SUM)
        #         total_loss += loss.item() / world_size

        #     if wandb_run and rank == 0:

        #         log_dict = {
        #             "eval/loss": total_loss / len(valid_loss_dataloader),
        #         }
        #         wandb_run.log(log_dict)
        #         print("eval loss", total_loss / len(valid_loss_dataloader))

        # # val generation accuracy
        # total_length = len(valid_gen_dataloader)

        # pbar = tqdm(
        #     colour="blue", desc=f"Test Accuracy", total=total_length, dynamic_ncols=True
        # )
        # cor, cor_cot, total = (
        #     torch.tensor(0, device=rank),
        #     torch.tensor(0, device=rank),
        #     torch.tensor(0, device=rank),
        # )

        # with torch.no_grad():
        #     parallel_model.eval()
        #     for idx, batch in enumerate(valid_gen_dataloader):
        #         test_idx = batch["idx"][0]

        #         batch = {
        #             k: v.to(rank)
        #             for k, v in batch.items()
        #             if v != None and k not in ["idx", "position_ids"]
        #         }
        #         # https://github.com/huggingface/transformers/issues/32492

        #         assert len(batch["input_ids"]) == 1
        #         answer = answers_val[test_idx.cpu().item()]
        #         answer_cot = cot_val[test_idx.cpu().item()]
        #         question = question_val[test_idx.cpu().item()]

        #         total += 1

        #         # synced_gpus=True in FSDP mode, as we need to keep # forward pass the same on each device
        #         outputs = parallel_model.generate(
        #             **batch,
        #             max_new_tokens=max_new_tokens,
        #             synced_gpus=not configs.only_eval,
        #         )

        #         text_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
        #         answer_output = text_output.split("#")[-1].replace(",", "").strip()
        #         cot_output = (
        #             ("\n".join(text_output.split("\n")[1:])).split("#")[0].strip()
        #         )

        #         if idx < 5 and rank == 0:
        #             # print some examples
        #             print(
        #                 f"Question {test_idx}: Answer = '{answer}' CoT = '{answer_cot}'"
        #             )
        #             print(f"Full output: '{tokenizer.decode(outputs[0])}'")
        #             print(f"Extracted Output: '{answer_output}'")

        #         cor += answer_output == answer
        #         cor_cot += cot_output == answer_cot

        #         pbar.update(1)
        #         pbar.set_description(
        #             f"Test accuracy: {round(float(cor.detach().float() / total.detach().float()), 2)}"
        #         )

        #     pbar.close()
        #     print(f"Device {rank}: Cor={cor}, CoT={cor_cot}, Total={total}")

        # dist.all_reduce(cor_cot, op=dist.ReduceOp.SUM)
        # dist.all_reduce(cor, op=dist.ReduceOp.SUM)
        # dist.all_reduce(total, op=dist.ReduceOp.SUM)

        # cor_cot = cor_cot.item()
        # cor = cor.item()
        # total = total.item()
        # if rank == 0:
        #     print(f"Accuracy on validation set: {cor} / {total} = {cor/total}")
        #     print(f"CoT match on validation set: {cor_cot} / {total} = {cor_cot/total}")
        # sys.stdout.flush()

        # if wandb_run:
        #     wandb_run.log({"eval/acc": cor / total, "eval/cot_em": cor_cot / total})

        if configs.only_eval:
            break

        # if (
        #     cor / total > best_acc
        #     and configs.save_only_improve
        #     and not configs.debug
        #     and not configs.only_eval
        # ):
        #     states = parallel_model.state_dict()

        #     if rank == 0:
        #         torch.save(states, os.path.join(save_dir, f"checkpoint_{epoch + 1}"))
        #         print("saving model.")

        #     best_acc = cor / total

        #     del states
        #     gc.collect()
        #     torch.cuda.empty_cache()


if __name__ == "__main__":
    main()