"""Quick test to see HotpotQA structure"""
from datasets import load_dataset

print("Loading HotpotQA...")
dataset = load_dataset("hotpot_qa", "fullwiki", cache_dir="./cache")

print("\nDataset splits:", dataset.keys())

# Get first example from validation
val_example = dataset["validation"][0]

print("\nFirst validation example keys:", val_example.keys())
print("\nContext type:", type(val_example['context']))
if isinstance(val_example['context'], dict):
    print("Context keys:", val_example['context'].keys())
    # Get first key
    first_key = list(val_example['context'].keys())[0] if val_example['context'] else None
    if first_key:
        print("First context entry:", first_key)
        print("First context value type:", type(val_example['context'][first_key]))
        print("First context value:", val_example['context'][first_key])
elif isinstance(val_example['context'], list):
    print("Context length:", len(val_example['context']))
    if val_example['context']:
        print("First context item type:", type(val_example['context'][0]))
        print("First context item:", val_example['context'][0])

print("\nSupporting facts type:", type(val_example['supporting_facts']))
if isinstance(val_example['supporting_facts'], dict):
    print("Supporting facts keys:", val_example['supporting_facts'].keys())
    first_key = list(val_example['supporting_facts'].keys())[0] if val_example['supporting_facts'] else None
    if first_key:
        print("First supporting fact key:", first_key)
        print("First supporting fact value:", val_example['supporting_facts'][first_key])
elif isinstance(val_example['supporting_facts'], list):
    if val_example['supporting_facts']:
        print("First supporting fact:", val_example['supporting_facts'][0])
        print("First supporting fact type:", type(val_example['supporting_facts'][0]))

