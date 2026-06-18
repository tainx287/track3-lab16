import json
from pathlib import Path

def prepare_data(input_path="data/hotpot_mini.json", output_path="data/hotpot_test.json", target_samples=100):
    print(f"Reading base data from {input_path}...")
    with open(input_path, "r", encoding="utf-8") as f:
        base_data = json.load(f)
        
    examples = []
    base_len = len(base_data)
    
    for i in range(target_samples):
        base_item = base_data[i % base_len]
        # Copy item and modify qid to be unique
        new_item = base_item.copy()
        new_item["qid"] = f"{base_item['qid']}_{i}"
        examples.append(new_item)
        
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(examples, f, indent=2, ensure_ascii=False)
    
    print(f"Saved {len(examples)} examples to {output_path}")

if __name__ == "__main__":
    prepare_data()
