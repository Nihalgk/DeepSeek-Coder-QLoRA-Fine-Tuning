import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from peft import PeftModel
import ast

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
    temperature=0.1, # Lower temperature for more deterministic output for evaluation
    max_new_tokens=150,
    pad_token_id=tokenizer.eos_token_id,
)

def generate_code_for_eval(instruction):
    prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
    
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        outputs = model.generate(**inputs, generation_config=generation_config)
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract only the response part
    response = response.split("### Response:\n")[-1].strip()
    
    # Attempt to extract a code block, assuming it might be wrapped in ```python ... ```
    if "```python" in response:
        response = response.split("```python")[1].split("```")[0].strip()
    elif "```" in response: # Fallback for generic code blocks
        response = response.split("```")[1].strip()
        
    return response

def is_valid_python(code_string):
    """Checks if a string is syntactically valid Python."""
    try:
        ast.parse(code_string)
        return True
    except (SyntaxError, ValueError, MemoryError):
        return False

if __name__ == "__main__":
    eval_instruction = "Write a Python function named 'add' that takes two numbers and returns their sum."
    
    print(f"Evaluating with instruction: \"{eval_instruction}\"")
    generated_code = generate_code_for_eval(eval_instruction)
    
    print("\nGenerated Code Snippet:")
    print(generated_code)
    print("-" * 30)
    
    if is_valid_python(generated_code):
        print("Evaluation Result: PASS (Generated code is syntactically valid Python)")
    else:
        print("Evaluation Result: FAIL (Generated code is not syntactically valid Python)")
