from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Using device:", torch.cuda.get_device_name(0))

model_path = r"E:/AI_Models/HuggingFace/neuraldaredevil-base/snapshots/6567010926ff93a5e9fb809534d61ab667a86674"

tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16
).to("cuda" if torch.cuda.is_available() else "cpu")

chat = pipeline("text-generation", model=model, tokenizer=tokenizer, device=0 if torch.cuda.is_available() else -1)

print("Chat with your model! Type 'exit' to quit.\n")
while True:
    user_input = input("You > ")
    if user_input.lower() in ["exit", "quit"]:
        break
    response = chat(user_input, max_new_tokens=256, temperature=0.7, do_sample=True)[0]["generated_text"]
    reply = response[len(user_input):].strip()
    print(f"AI > {reply}\n")
