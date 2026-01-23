import argparse
import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig
from utils import format_training_data

def train(args):
    # Load Dataset
    data_files = {"train": args.train_file}
    if args.val_file:
        data_files["validation"] = args.val_file

    dataset = load_dataset("json", data_files=data_files)

    # Determine model loading parameters
    trust_remote_code = True if "phi" in args.model_name else False
    use_cuda = torch.cuda.is_available()

    print(f"Loading model: {args.model_name} (Type: {args.model_type})")

    if args.model_type == "causal":
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            torch_dtype="auto",
            trust_remote_code=trust_remote_code,
            # load_in_8bit=use_cuda # Optional: enable if bitsandbytes is installed and GPU is present
        )
        task_type = TaskType.CAUSAL_LM
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            args.model_name,
            trust_remote_code=trust_remote_code
        )
        task_type = TaskType.SEQ_2_SEQ_LM

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # LoRA Config
    # Heuristic for target modules based on notebook content for Phi-2
    target_modules = None
    if "phi" in args.model_name:
        target_modules = ['Wqkv','out_proj']

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=target_modules,
        bias="none",
        task_type=task_type
    )

    # Training Arguments (SFTConfig)
    training_args = SFTConfig(
        output_dir=args.output_dir,
        eval_strategy="steps" if args.val_file else "no",
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        logging_dir=f"{args.output_dir}/logs",
        logging_steps=10,
        save_strategy="epoch",
        fp16=use_cuda,
        use_cpu=not use_cuda,
        max_length=512
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=dataset['train'],
        eval_dataset=dataset['validation'] if args.val_file else None,
        formatting_func=format_training_data,
        peft_config=peft_config,
    )

    print("Starting training...")
    trainer.train()

    print("Saving model...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Model saved to {args.output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a model for biomedical lay summarization")
    parser.add_argument("--model_name", type=str, required=True, help="Pretrained model name (e.g., microsoft/phi-2)")
    parser.add_argument("--model_type", type=str, default="causal", choices=["causal", "seq2seq"], help="Model type: causal or seq2seq")
    parser.add_argument("--train_file", type=str, required=True, help="Path to training data (jsonl)")
    parser.add_argument("--val_file", type=str, help="Path to validation data (jsonl)")
    parser.add_argument("--output_dir", type=str, default="./output", help="Output directory")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=2e-5, help="Learning rate")

    args = parser.parse_args()
    train(args)
