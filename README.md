# Biomedical Lay Summarization Project

## 📖 Overview

This project explores the use of **Language Model (LM) based methods** to generate lay summaries of medical articles, focusing on **resource and cost-efficient approaches** to enhance accessibility for the general public. By converting complex biomedical literature into easily understandable summaries, this work bridges the gap between scientific research and public health literacy.

The project utilizes **state-of-the-art transformer models** including T5-Base, T5-Large, FlanT5-Base, BioGPT, Phi-2, and Falconsi-Medical_summarisation, all fine-tuned on **eLife and PLOS datasets**. A specific fine-tuning technique known as **LoRA (Low-Rank Adaptation of Large Language Models)** along with **PEFT (Parameter Efficient Fine-tuning)** was employed to improve model performance while maintaining computational efficiency.

## 🎯 Objectives

- Develop resource-efficient biomedical text summarization models for lay audiences
- Compare performance across multiple state-of-the-art language models
- Implement advanced fine-tuning techniques (LoRA + PEFT) for optimal performance
- Evaluate models on relevance, readability, and factuality metrics
- Identify the most efficient model in terms of size, performance, and resource utilization
- Enable better public access to biomedical research findings

## 🏗️ Model Architecture & Approach

### Language Models Explored
- **T5-Base** - Text-to-Text Transfer Transformer (Base variant)
- **T5-Large** - Text-to-Text Transfer Transformer (Large variant)
- **FlanT5-Base** - Instruction-tuned T5 model
- **BioGPT** - Biomedical domain-specific GPT model
- **Phi-2** - Microsoft's efficient language model
- **Falconsi-Medical_summarisation** - Specialized medical summarization model

### Fine-tuning Techniques
- **LoRA (Low-Rank Adaptation)**: Efficient adaptation method that reduces trainable parameters
- **PEFT (Parameter Efficient Fine-tuning)**: Advanced technique for resource-efficient model training

### Datasets
- **eLife**: Open-access biomedical research articles
- **PLOS**: Public Library of Science biomedical publications

## 📁 Project Structure

```
lays-bio-summery/
├── README.md                           # Project documentation
├── train.py                            # Script for training models
├── evaluate_model.py                   # Script for evaluating models
├── utils.py                            # Utility functions
├── create_dummy_data.py                # Script to generate mock data for testing
├── requirements.txt                    # Python dependencies
├── ANALYSIS_REPORT.md                  # Code quality analysis report
├── Model_training(biolaysumm).ipynb    # Original training notebook (deprecated)
├── Evaluation.ipynb                    # Original evaluation notebook (deprecated)
├── CONTRIBUTING.md                     # Contribution guidelines
└── LICENSE                             # MIT License
```

## 🛠️ Technologies Used

- **Python**: Primary programming language
- **TensorFlow & PyTorch**: Deep learning frameworks
- **Hugging Face Transformers**: Pre-trained model library
- **LoRA & PEFT**: Efficient fine-tuning techniques
- **Natural Language Processing**: Advanced text processing

## 🚀 Getting Started

### Prerequisites

```bash
# Install required dependencies
pip install -r requirements.txt
```

### Mock Data Generation (For Testing)

If you don't have access to the full dataset, you can generate dummy data to test the pipeline:

```bash
python create_dummy_data.py
```
This will create `dummy_data.jsonl`.

### Training

To train a model (e.g., Phi-2):

```bash
python train.py \
  --model_name microsoft/phi-2 \
  --model_type causal \
  --train_file dummy_data.jsonl \
  --output_dir output_phi2 \
  --epochs 1
```

For T5 (Seq2Seq):

```bash
python train.py \
  --model_name google/flan-t5-base \
  --model_type seq2seq \
  --train_file dummy_data.jsonl \
  --output_dir output_t5 \
  --epochs 1
```

### Evaluation

To evaluate a trained model:

```bash
python evaluate_model.py \
  --model_path output_phi2 \
  --model_type causal \
  --test_file dummy_data.jsonl \
  --output_dir results_phi2
```

## 📊 Evaluation Metrics

### Relevance Assessment
- **ROUGE (1, 2, L)**: Measures overlap between generated and reference summaries
- **BERTScore**: Semantic similarity assessment using contextualized embeddings

### Readability Analysis
- **Flesch-Kincaid Grade Level (FKGL)**: Measures text complexity and grade level
- **Dale-Chall Readability Score (DCRS)**: Evaluates ease of understanding for lay readers

### Factuality Verification
- **SummaC**: Ensures factual consistency with original articles

## 🏆 Key Findings & Results

### Model Performance Outcomes
- **Fine-tuned BioGPT and Phi-2** models significantly improved across all three dimensions: relevance, readability, and factuality
- **BioGPT and Falconsi** outperformed T5 models, highlighting the significant benefits of biomedical domain pre-training
- **Flan T5 models** demonstrated better readability but showed poorer performance in relevance and factuality metrics
- **Smaller Flan T5 variant** surprisingly outperformed its larger counterpart

### 🥇 Champion Model: Phi-2
**Phi-2 emerged as the most efficient model** when evaluated comprehensively across:
- ✅ **Model Size**: Compact and resource-friendly
- ✅ **Performance**: Superior across all evaluation metrics
- ✅ **Resource Utilization**: Optimal computational efficiency
- ✅ **Cost-effectiveness**: Best performance-to-resource ratio

## 🔬 Use Cases & Applications

- **Patient Education**: Convert medical research into patient-friendly summaries
- **Healthcare Communication**: Bridge gap between medical professionals and patients
- **Public Health Literacy**: Make biomedical research accessible to general public
- **Medical Journalism**: Support science writers and health journalists
- **Educational Resources**: Create teaching materials for health education
- **Policy Making**: Provide accessible summaries for health policy decisions

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on:
- Code contributions
- Bug reports
- Feature requests
- Documentation improvements

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🏅 Research Impact

This work contributes to:
- **Democratizing Medical Knowledge**: Making research accessible to all
- **Advancing NLP in Healthcare**: Pushing boundaries of medical text processing
- **Resource-Efficient AI**: Demonstrating effective use of LoRA and PEFT
- **Evaluation Methodology**: Comprehensive framework for summarization assessment

## 👨‍💻 Author

**Sanket Mane** - [@sank29mane](https://github.com/sank29mane)

*Researcher in Biomedical NLP and Efficient Language Models*

## 📞 Contact

For questions, collaborations, or research discussions:
- GitHub Issues: [Create an issue](https://github.com/sank29mane/lays-bio-summery/issues)
- Research Inquiries: Through GitHub profile

## 📚 Citation

If you use this work in your research, please consider citing:

```bibtex
@misc{mane2024biolaysumm,
  title={Resource-Efficient Biomedical Lay Summarization using LoRA and PEFT},
  author={Mane, Sanket},
  year={2024},
  url={https://github.com/sank29mane/lays-bio-summery}
}
```

---

⭐ **Star this repository if you find it useful!** ⭐

*Last updated: June 2025*
