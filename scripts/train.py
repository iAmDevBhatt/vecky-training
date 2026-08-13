import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from datasets import load_dataset
from peft import LoraConfig, get_peft_model

# 1. Model path: use local if available, else Hub
LOCAL_MODEL_PATH = "E:/vecky/Mistral_7B_v0_1"
HUB_MODEL_ID = "mistralai/Mistral-7B-v0.1"

if os.path.isdir(LOCAL_MODEL_PATH):
    model_name = LOCAL_MODEL_PATH
    print(f"Loading model from local path: {LOCAL_MODEL_PATH}")
else:
    model_name = HUB_MODEL_ID
    print(f"Local model not found, loading from Hugging Face Hub: {HUB_MODEL_ID}")

# 2. Load base model + tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    # or: tokenizer.add_special_tokens({'pad_token': '[PAD]'}); model.resize_token_embeddings(len(tokenizer))


# 3. Apply LoRA (efficient fine-tuning)
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],  # attention layers
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)

# 4. Load your dataset (replace with your processed file)
dataset = load_dataset("json", data_files="data/processed/train.json")

def tokenize(batch):
    tokens = tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=512
    )
    # For causal LM, labels are just the input_ids shifted
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

tokenized_dataset = dataset.map(tokenize, batched=True)

# 5. Training arguments
training_args = TrainingArguments(
    output_dir="./models/mistral-finetuned",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    learning_rate=2e-4,
    fp16=True,
    logging_dir="./logs",          # still valid
    save_strategy="epoch",
    save_total_limit=2,                     
    report_to="tensorboard"        # tells Trainer to log to TensorBoard
)

# 6. Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"]
)

# 7. Train + save
trainer.train()
trainer.save_model("./models/mistral-finetuned")