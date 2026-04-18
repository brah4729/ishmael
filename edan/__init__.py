import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from datasets import load_dataset

# We use huggingface to download the model directly.
# The user will need to accept the Gemma license on HuggingFace and provide a token.
MODEL_ID = "google/gemma-2b"
# The token is read from the environment (which we will set in the Colab notebook).
hf_token = os.environ.get("HF_TOKEN")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16  # Using float16 for broader compatibility (T4 GPU friendly)
)

print(f"Loading {MODEL_ID} from HuggingFace...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=hf_token)

# Gemma specifically requires fixing the padding token if using fp16/bf16
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Memory cleanup before loading model
if torch.cuda.is_available():
    torch.cuda.empty_cache()

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    token=hf_token
)

model.gradient_checkpointing_enable()
model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=16,  # Reduced from 32 to memory optimize for Colab T4
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
dataset = load_dataset("Abirate/english_quotes", split="train")

# Allows Colab to dynamically override the save path (e.g., to Google Drive)
output_dir = os.environ.get("OUTPUT_DIR", "./gemma-2b-finetuned")
adapter_dir = os.environ.get("ADAPTER_DIR", "./gemma-2b-adapter")

training_args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=2,  # Lowered from 4 to fit in 15GB VRAM
    gradient_accumulation_steps=4,  # Increased to maintain effective batch size of 8
    learning_rate=2e-4,          
    logging_steps=10,
    max_steps=150,
    optim="paged_adamw_32bit",    
    fp16=True, # T4 GPUs handle FP16 best, BF16 is for Ampere (A100/3090+)
    save_strategy="steps",
    save_steps=50,
    report_to="none"
)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    dataset_text_field="quote",
    max_seq_length=512,  # Halved from 1024 for VRAM safety margin   
    args=training_args,
    peft_config=lora_config,
)

print("Starting Fine-tuning...")
trainer.train()

# Save final adapters and tokenizer
trainer.model.save_pretrained(adapter_dir)
tokenizer.save_pretrained(adapter_dir)
print(f"Done! Model adapter saved to {adapter_dir}")