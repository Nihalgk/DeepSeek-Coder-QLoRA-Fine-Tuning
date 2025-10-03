import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from peft import PeftModel

# Base model and adapter paths
model_name = "deepseek-ai/deepseek-coder-1.3b-base"
adapter_path = "/home/aviinashh/projects/deepseek-python-qlora/qlora-python/final_adapter"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

# Load base model
base_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    load_in_4bit=True,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True,
)

# Load PEFT model
model = PeftModel.from_pretrained(base_model, adapter_path)

# Generation config
generation_config = GenerationConfig(
    do_sample=True,
    top_p=0.9,
    temperature=0.7,
    max_new_tokens=256,
    pad_token_id=tokenizer.eos_token_id,
)

def generate_response(instruction):
    prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
    
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        outputs = model.generate(**inputs, generation_config=generation_config)
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract only the response part
    response = response.split("### Response:\n")[-1].strip()
    
    return response

if __name__ == "__main__":
    instructions = [
        "Write a Python function to calculate the factorial of a number.",
        "Create a Python class to represent a simple bank account.",
        "Implement a binary search algorithm in Python.",
    ]
    
    print("--- Generating Responses ---")
    for i, instruction in enumerate(instructions):
        print(f"\nInstruction {i+1}: {instruction}")
        response = generate_response(instruction)
        print(f"Response {i+1}:\n{response}")
        print("-" * 30)
