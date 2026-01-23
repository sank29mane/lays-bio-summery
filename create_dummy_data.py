import json
import os
import random

def create_dummy_data(output_path="dummy_data.jsonl", num_samples=10):
    data = []
    for i in range(num_samples):
        sample = {
            "id": f"dummy_{i}",
            "article": f"This is a dummy article text for sample {i}. It contains some scientific terms like mitochondria and photosynthesis. " * 50,
            "lay_summary": f"This is a simple summary of sample {i}.",
            "headings": ["Introduction", "Methods", "Results", "Discussion"],
            "keywords": ["science", "dummy", "test"]
        }
        data.append(sample)

    with open(output_path, 'w') as f:
        for entry in data:
            f.write(json.dumps(entry) + '\n')

    print(f"Created {output_path} with {num_samples} samples.")

if __name__ == "__main__":
    create_dummy_data()
