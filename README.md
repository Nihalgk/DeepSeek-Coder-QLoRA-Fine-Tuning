# 🚀 DeepSeek-- **Memory-Efficient Training**: Successfully fine-tuned a 1.3B parameter model on consumer hardware (RTX 4060 - 8GB VRAM)
- **Parameter Efficiency**: Reduced trainable parameters by ~99% using LoRA adaptation
- **Production-Ready Pipeline**: Complete MLOPs workflow from training to inference and evaluation
- **Optimized Performance**: Implemented 4-bit quantization with advanced optimization techniques

## 👨‍💻 Author

**NIHAL GAGAN KUNTE**  
🔗 Email: nihalgagan07@gmail.com  
🔗 LinkedIn: [Connect with me](https://www.linkedin.com/in/nihal-gagan07/)  
🔗 GitHub: [View more projects](https://github.com/Nihalgk)  

*Passionate about pushing the boundaries of AI and machine learning through innovative engineering solutions*

## 🛠️ Technical StackFine-Tuning with QLoRA

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/🤗-Transformers-yellow)](https://huggingface.co/transformers/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **A production-ready implementation of Parameter-Efficient Fine-Tuning (PEFT) using QLoRA on DeepSeek-Coder for specialized Python code generation**

## 🎯 Project Overview

This project demonstrates advanced **Large Language Model (LLM) fine-tuning techniques** by implementing **QLoRA (Quantized Low-Rank Adaptation)** on the DeepSeek-Coder-1.3B model. The system efficiently fine-tunes a state-of-the-art code generation model using minimal hardware resources while maintaining performance quality.

### 🔥 Key Achievements
- **Memory-Efficient Training**: Successfully fine-tuned a 1.3B parameter model on consumer hardware (RTX 4060 - 8GB VRAM)
- **Parameter Efficiency**: Reduced trainable parameters by ~99% using LoRA adaptation
- **Production-Ready Pipeline**: Complete MLOps workflow from training to inference and evaluation
- **Optimized Performance**: Implemented 4-bit quantization with advanced optimization techniques

## 🛠️ Technical Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| **Base Model** | DeepSeek-Coder-1.3B | Foundation LLM for code generation |
| **Fine-Tuning** | QLoRA + PEFT | Parameter-efficient training |
| **Quantization** | BitsAndBytesConfig (4-bit) | Memory optimization |
| **Framework** | PyTorch + HuggingFace Transformers | ML infrastructure |
| **Dataset** | Vezora/Tested-22k-Python-Alpaca | 4K curated Python samples |
| **Optimization** | AdamW 8-bit + Mixed Precision | Training efficiency |

## 🏗️ Architecture & Implementation

### Advanced QLoRA Configuration
```python
# Sophisticated LoRA setup targeting multiple attention components
lora_config = LoraConfig(
    lora_alpha=16,
    lora_dropout=0.05,
    r=64,  # Rank for adaptation matrices
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", 
                   "gate_proj", "up_proj", "down_proj"]
)
```

### Memory-Optimized Quantization
- **4-bit NF4 Quantization**: Reduces model size by 75% while preserving quality
- **Double Quantization**: Additional compression without performance loss
- **Mixed Precision Training**: FP16 for optimal speed/memory balance

## 🚀 Quick Start

### Prerequisites
```bash
# GPU with 8GB+ VRAM recommended
# Python 3.8+ required
# CUDA 11.8+ for optimal performance
```

### Installation & Setup
```bash
# Clone and setup environment
git clone <repository-url>
cd deepseek-python-qlora
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/Mac
source .venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### Training Pipeline
```bash
# 1. Fine-tune the model (~ 2-3 hours on RTX 4060)
python train.py

# 2. Run inference with fine-tuned model
python infer.py

# 3. Evaluate model performance
python eval_basic.py
```

## 📊 Results & Performance

### Training Metrics
- **Training Time**: ~2-3 hours on RTX 4060 (8GB)
- **Memory Usage**: ~6.5GB VRAM during training
- **Dataset Size**: 4,000 carefully curated Python code samples
- **Convergence**: Stable loss reduction with minimal overfitting

### Model Capabilities
The fine-tuned model excels at:
- ✅ **Algorithm Implementation**: Binary search, sorting, data structures
- ✅ **Object-Oriented Programming**: Classes, inheritance, encapsulation
- ✅ **Mathematical Functions**: Calculations, statistical operations
- ✅ **Code Documentation**: Well-commented, readable code generation

## 🔧 Advanced Features

### Intelligent Prompt Engineering
```python
def format_prompt(instruction):
    return f"""### Instruction:
{instruction}

### Response:
{response}"""
```

### Optimized Generation Pipeline
- **Dynamic Sampling**: Top-p nucleus sampling with temperature control
- **Context Management**: Efficient token management for long sequences
- **Quality Assurance**: Built-in code validation and syntax checking

## 📁 Project Structure

```
deepseek-python-qlora/
├── 📄 train.py              # Main training script with QLoRA implementation
├── 📄 infer.py              # Inference pipeline for code generation
├── 📄 eval_basic.py         # Model evaluation and benchmarking
├── 📄 requirements.txt      # Dependency management
├── 📁 qlora-python/         # Model checkpoints and adapters
│   ├── 📁 checkpoint-500/   # Intermediate training state
│   └── 📁 final_adapter/    # Production-ready fine-tuned model
└── 📄 README.md            # This file
```

## 🎓 Skills Demonstrated

This project showcases proficiency in:

| Domain | Skills |
|--------|---------|
| **Machine Learning** | LLM Fine-tuning, Transfer Learning, PEFT |
| **Deep Learning** | PyTorch, Neural Architecture, Optimization |
| **MLOps** | Model Training Pipelines, Checkpointing, Evaluation |
| **Systems** | GPU Programming, Memory Management, Quantization |
| **Software Engineering** | Clean Code, Documentation, Modular Design |

## 🔬 Technical Deep Dive

### Memory Optimization Techniques
1. **Gradient Checkpointing**: Trades computation for memory
2. **Parameter Freezing**: Only fine-tune adapter layers
3. **Batch Size Optimization**: Balanced throughput and memory usage
4. **Mixed Precision**: FP16 training with automatic loss scaling

### Quality Assurance
- **Reproducible Results**: Fixed random seeds and deterministic operations
- **Comprehensive Logging**: Detailed training metrics and debugging info
- **Error Handling**: Robust exception management throughout pipeline
- **Code Validation**: Syntax checking for generated code samples

## 🚀 Future Enhancements

- [ ] **Multi-GPU Scaling**: Distributed training implementation
- [ ] **Advanced Evaluation**: BLEU/ROUGE scores, human evaluation
- [ ] **Web Interface**: Gradio/Streamlit deployment
- [ ] **API Integration**: RESTful service for production use
- [ ] **Continuous Learning**: Online adaptation mechanisms

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **DeepSeek AI** for the base model architecture
- **HuggingFace** for the transformers ecosystem  
- **Microsoft** for the BitsAndBytesConfig optimization
- **Vezora** for the high-quality Python dataset

---

*⭐ If this project helped you or showcases interesting techniques, please consider starring it!*
