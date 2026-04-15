import torch
import kagglehub
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from datasets import load_dataset
MODEL_PATH = kagglehub.model_download("google/gemma-4/transformers/gemma-4-e4b")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)
print("Loading Gemma 4 E4B...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb_config,
    device_map="auto"
)
model.gradient_checkpointing_enable()
model = prepare_model_for_kbit_training(model)
lora_config = LoraConfig(
    r=32,
    lora_alpha=64,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)
dataset = load_dataset("Abirate/english_quotes", split="train")
training_args = TrainingArguments(
    output_dir="./gemma-4-e4b-finetuned",
    per_device_train_batch_size=4,  
    gradient_accumulation_steps=2,
    learning_rate=1e-4,          
    logging_steps=10,
    max_steps=150,
    optim="paged_adamw_32bit",    
    bf16=True,
    save_strategy="steps",
    save_steps=50,
    report_to="none"
)
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    dataset_text_field="quote",
    max_seq_length=1024,     
    args=training_args,
    peft_config=lora_config,
)
print("Starting E4B fine-tuning...")
trainer.train()
trainer.model.save_pretrained("./gemma-4-e4b-adapter")
print("Done! Model adapter saved to ./gemma-4-e4b-adapter")