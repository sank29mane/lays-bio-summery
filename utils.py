import pandas as pd
import evaluate
import textstat
import nltk
import torch
import numpy as np
from statistics import mean
from summac.model_summac import SummaCConv, SummaCImager
from summac.utils_misc import batcher

# Download NLTK data
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab")

# Monkeypatch SummaCImager to fix compatibility with newer transformers
def patched_build_image(self, original, generated):
    cache_key = (original, generated)
    if self.use_cache and cache_key in self.cache:
        cached_image = self.cache[cache_key]
        cached_image = cached_image[:, :self.max_doc_sents, :]
        return cached_image

    dataset, N_ori, N_gen = self.build_chunk_dataset(original, generated)

    if len(dataset) == 0:
        return np.zeros((3, 1, 1))

    image = np.zeros((3, N_ori, N_gen))

    if self.model is None:
        self.load_nli()

    for batch in batcher(dataset, batch_size=20):
        batch_prems = [b["premise"] for b in batch]
        batch_hypos = [b["hypothesis"] for b in batch]
        # FIX: Changed truncation_strategy="only_first" to truncation="only_first"
        batch_tokens = self.tokenizer.batch_encode_plus(list(zip(batch_prems, batch_hypos)), padding=True, truncation="only_first", max_length=self.max_input_length, return_tensors="pt")
        with torch.no_grad():
            model_outputs = self.model(**{k: v.to(self.device) for k, v in batch_tokens.items()})

        batch_probs = torch.nn.functional.softmax(model_outputs["logits"], dim=-1)
        batch_evids = batch_probs[:, self.entailment_idx].tolist()
        batch_conts = batch_probs[:, self.contradiction_idx].tolist()
        batch_neuts = batch_probs[:, self.neutral_idx].tolist()

        for b, evid, cont, neut in zip(batch, batch_evids, batch_conts, batch_neuts):
            image[0, b["doc_i"], b["gen_i"]] = evid
            image[1, b["doc_i"], b["gen_i"]] = cont
            image[2, b["doc_i"], b["gen_i"]] = neut

    if self.use_cache:
        self.cache[cache_key] = image
    return image

def patched_build_images(self, originals, generateds, batch_size=128):
    todo_originals, todo_generateds = [], []
    for ori, gen in zip(originals, generateds):
        cache_key = (ori, gen)
        if cache_key not in self.cache:
            todo_originals.append(ori)
            todo_generateds.append(gen)

    total_dataset = []
    todo_images = []
    for pair_idx, (ori, gen) in enumerate(zip(todo_originals, todo_generateds)):
        dataset, N_ori, N_gen = self.build_chunk_dataset(ori, gen, pair_idx=pair_idx)
        if len(dataset) == 0:
            image = np.zeros((3, 1, 1))
        else:
            image = np.zeros((3, N_ori, N_gen))
        todo_images.append(image)
        total_dataset += dataset
    if len(total_dataset) > 0 and self.model is None: # Can't just rely on the cache
        self.load_nli()

    for batch in batcher(total_dataset, batch_size=batch_size):
        batch_prems = [b["premise"] for b in batch]
        batch_hypos = [b["hypothesis"] for b in batch]
        # FIX: Changed truncation_strategy="only_first" to truncation="only_first"
        batch_tokens = self.tokenizer.batch_encode_plus(list(zip(batch_prems, batch_hypos)), padding=True, truncation="only_first", max_length=self.max_input_length, return_tensors="pt")
        with torch.no_grad():
            model_outputs = self.model(**{k: v.to(self.device) for k, v in batch_tokens.items()})

        batch_probs = torch.nn.functional.softmax(model_outputs["logits"], dim=-1)
        batch_evids = batch_probs[:, self.entailment_idx].tolist()
        batch_conts = batch_probs[:, self.contradiction_idx].tolist()
        batch_neuts = batch_probs[:, self.neutral_idx].tolist()

        for b, evid, cont, neut in zip(batch, batch_evids, batch_conts, batch_neuts):
            image = todo_images[b["pair_idx"]]
            image[0, b["doc_i"], b["gen_i"]] = evid
            image[1, b["doc_i"], b["gen_i"]] = cont
            image[2, b["doc_i"], b["gen_i"]] = neut

    for pair_idx, (ori, gen) in enumerate(zip(todo_originals, todo_generateds)):
        cache_key = (ori, gen)
        self.cache[cache_key] = todo_images[pair_idx]

    images = [self.cache[(ori, gen)] for ori, gen in zip(originals, generateds)]
    return images

# Apply patches
SummaCImager.build_image = patched_build_image
SummaCImager.build_images = patched_build_images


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
