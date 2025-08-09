#################################################################################################################################################
# This file contains the functions that are commonly used in the code flow

import os
import openai

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file
openai.api_key = os.environ['OPENAI_API_KEY']

import numpy as np

################################
# For loading Llama3.1 model
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    
def create_sft_bnb_config(bits = 4):
    bnb_config = None
    if bits == 4:
        print(f"4Bit quantification applied!")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
    elif bits == 8:
        print(f"8Bit quantification applied!")
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True
        )        
    else:
        print(f"No quantification applied!")
        bnb_config = None

    return bnb_config

def load_llm_model(model_name, bnb_config, add_eos_token=True, max_memory = f'{40960}MB'):
    
    n_gpus = torch.cuda.device_count()
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto", # dispatch efficiently the model on the available resources
        max_memory = {i: max_memory for i in range(n_gpus)},
        #torch_dtype=torch.bfloat16,
    )   
    tokenizer = AutoTokenizer.from_pretrained(model_name, add_eos_token=add_eos_token)
    return model, tokenizer

############################### General utils
# Function to compute cosine similarity
def cosine_similarity(vec_a, vec_b):
    dot_product = np.dot(vec_a, vec_b)
    magnitude = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
    if magnitude == 0:
        return 0
    return dot_product / magnitude


