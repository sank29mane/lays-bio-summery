import pandas as pd
import evaluate
import textstat
import nltk
from statistics import mean
from summac.model_summac import SummaCConv

# Download NLTK data
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab")

# Load metrics
rouge_metric = evaluate.load("rouge")
bertscore_metric = evaluate.load("bertscore")

def compute_rouge(predictions, references):
    """
    Compute ROUGE scores.
    """
    results = rouge_metric.compute(predictions=predictions, references=references)
    return results

def compute_bertscore(predictions, references, lang="en"):
    """
    Compute BERTScore.
    """
    results = bertscore_metric.compute(predictions=predictions, references=references, lang=lang)
    return {
        "precision": mean(results["precision"]),
        "recall": mean(results["recall"]),
        "f1": mean(results["f1"])
    }

def calculate_readability_scores(text):
    """
    Compute Flesch-Kincaid Grade Level and Dale-Chall Readability Score.
    """
    fkgl = textstat.flesch_kincaid_grade(text)
    dcrs = textstat.dale_chall_readability_score(text)
    return {"fkgl": fkgl, "dcrs": dcrs}

def compute_summac(predictions, inputs, device="cpu"):
    """
    Compute SummaC Conv score.
    """
    # Note: SummaC might be heavy to load, so we might want to load it only when needed or cache it.
    # For now, we initialize it here. Ideally, pass the model in.
    model_conv = SummaCConv(models=["vitc"], bins='percentile', granularity="sentence", nli_labels="e", device=device, start_file="default", agg="mean")
    score_conv = model_conv.score(inputs, predictions)
    return score_conv["scores"]

def format_training_data(example):
    """
    Format data for training.
    """
    if isinstance(example['article'], list):
        output_texts = []
        for i in range(len(example['article'])):
            text = f"Summarise the following article in simple/lay terms\n### article: {example['article'][i]}\n\n### lay_summary: {example['lay_summary'][i]}\n"
            output_texts.append(text)
        return output_texts
    else:
        return f"Summarise the following article in simple/lay terms\n### article: {example['article']}\n\n### lay_summary: {example['lay_summary']}\n"
