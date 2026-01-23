import argparse
import torch
import json
import os
from datasets import load_dataset
from transformers import pipeline, AutoModelForSeq2SeqLM, AutoTokenizer, AutoModelForCausalLM
from utils import compute_rouge, compute_bertscore, calculate_readability_scores, compute_summac

def evaluate_model(args):
    # Load Dataset
    data_files = {"validation": args.test_file}
    dataset = load_dataset("json", data_files=data_files)
    test_data = dataset['validation']

    # Load Model & Tokenizer
    trust_remote_code = True if "phi" in args.model_path or "falcon" in args.model_path else False

    # Determine task
    if args.model_type == "causal":
        try:
            model = AutoModelForCausalLM.from_pretrained(args.model_path, trust_remote_code=trust_remote_code)
        except OSError: # Fallback if it's a seq2seq model saved/loaded incorrectly or ambiguous
             model = AutoModelForSeq2SeqLM.from_pretrained(args.model_path, trust_remote_code=trust_remote_code)
        task = "text-generation"
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model_path, trust_remote_code=trust_remote_code)
        task = "summarization"

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=trust_remote_code)

    # Create Pipeline
    device = 0 if torch.cuda.is_available() else -1
    # Note: for causal LM text-generation, we might need to handle stop tokens or max length carefully
    summarizer = pipeline(task, model=model, tokenizer=tokenizer, device=device)

    results = []

    print(f"Evaluating {len(test_data)} samples...")

    predictions = []
    references = []
    inputs = []

    for i, sample in enumerate(test_data):
        input_text = sample['article'][:1024] # Truncate for efficiency/context limit
        reference_summary = sample['lay_summary']

        if args.model_type == "causal":
             # Prompt engineering for causal LM
             prompt = f"Summarise the following article in simple terms:\n{input_text}\nSummary:"
             # Note: max_new_tokens controls generated length
             output = summarizer(prompt, max_new_tokens=250, min_length=80, do_sample=False)
             # Extract generated text. Pipeline usually returns the whole text for text-generation
             full_text = output[0]['generated_text']
             # Try to strip prompt
             if full_text.startswith(prompt):
                 generated_summary = full_text[len(prompt):].strip()
             else:
                 generated_summary = full_text.strip()
        else:
             prompt = f"summarize in simple terms: {input_text}"
             output = summarizer(prompt, max_length=250, min_length=80, do_sample=False)
             generated_summary = output[0]['summary_text'].strip()

        predictions.append(generated_summary)
        references.append(reference_summary)
        inputs.append(input_text)

        # Calculate readability for this sample
        readability = calculate_readability_scores(generated_summary)

        results.append({
            "id": sample.get("id", i),
            "generated_summary": generated_summary,
            "readability": readability
        })

        if (i+1) % 10 == 0:
            print(f"Processed {i+1} samples")

        if args.limit and i+1 >= args.limit:
            break

    # Compute Aggregate Metrics
    print("Computing ROUGE...")
    rouge_scores = compute_rouge(predictions, references)

    print("Computing BERTScore...")
    bert_scores = compute_bertscore(predictions, references)

    print("Computing SummaC...")
    # This might be slow, so maybe make it optional? I'll include it for now.
    try:
        summac_scores = compute_summac(predictions, inputs)
        avg_summac = sum(summac_scores) / len(summac_scores)
    except Exception as e:
        print(f"SummaC computation failed: {e}")
        avg_summac = None

    # Aggregate Readability
    avg_fkgl = sum([r['readability']['fkgl'] for r in results]) / len(results)
    avg_dcrs = sum([r['readability']['dcrs'] for r in results]) / len(results)

    final_metrics = {
        "rouge": rouge_scores,
        "bertscore": bert_scores,
        "summac_conv": avg_summac,
        "avg_fkgl": avg_fkgl,
        "avg_dcrs": avg_dcrs
    }

    print("\nFinal Metrics:")
    print(json.dumps(final_metrics, indent=2))

    # Save results
    output_file = f"{args.output_dir}/evaluation_results.json"
    os.makedirs(args.output_dir, exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump({"metrics": final_metrics, "details": results}, f, indent=2)
    print(f"Results saved to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a biomedical lay summarization model")
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained model or model name")
    parser.add_argument("--model_type", type=str, default="causal", choices=["causal", "seq2seq"], help="Model type")
    parser.add_argument("--test_file", type=str, required=True, help="Path to test data (jsonl)")
    parser.add_argument("--output_dir", type=str, default="./results", help="Output directory")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples for testing")

    args = parser.parse_args()
    evaluate_model(args)
