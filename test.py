
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel, T5EncoderModel

# ============================================================
# CONFIGURATION
# ============================================================

ESM_MODEL = "facebook/esm2_t33_650M_UR50D"
PROTT5_MODEL = "Rostlab/prot_t5_xl_uniref50"

# Example protein sequence (replace with your own)
SEQUENCE = (
    "MKWVTFISLL FLFSSAYS"
    "RSLGNVLVCVLAHHFGK"
)

OUTPUT_FILE = "test_embeddings.npz"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Device: {DEVICE}")

if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ============================================================
# SEQUENCE PREPROCESSING
# ============================================================

sequence = "".join(SEQUENCE.split()).upper()

# ProtT5 preprocessing:
# replace uncommon amino acids with X
prott5_sequence = sequence.translate(
    str.maketrans("UZOB", "XXXX")
)

valid_amino_acids = set("ACDEFGHIKLMNPQRSTVWYX")

if not set(sequence).issubset(valid_amino_acids | set("UZOB")):
    raise ValueError("Invalid amino acid characters in sequence")

print(f"\nSequence length: {len(sequence)}")


# ============================================================
# EMBEDDING EXTRACTION
# ============================================================

def extract_embedding(tokenizer, model, sequence, prott5=False):

    # ProtT5 expects amino acids separated by spaces
    if prott5:
        sequence = " ".join(sequence)

    inputs = tokenizer(
        sequence,
        return_tensors="pt",
        add_special_tokens=True,
        return_special_tokens_mask=True
    )

    # Identify special tokens (CLS, EOS, etc.)
    special_mask = inputs.pop("special_tokens_mask")

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    special_mask = special_mask.to(DEVICE).bool()

    with torch.inference_mode():
        outputs = model(**inputs)

    # Shape: (1, sequence_length, embedding_dimension)
    hidden_states = outputs.last_hidden_state

    # Exclude padding and special tokens
    valid_mask = (
        inputs["attention_mask"].bool()
        & ~special_mask
    )

    # Mean pooling over amino acid residues
    embedding = hidden_states[0, valid_mask[0], :].mean(dim=0)

    return embedding.float().cpu().numpy()


# ============================================================
# 1. ESM-2
# ============================================================

print("\n" + "=" * 50)
print("Loading ESM-2")
print("=" * 50)

esm_tokenizer = AutoTokenizer.from_pretrained(
    ESM_MODEL,
    local_files_only=True
)

esm_model = AutoModel.from_pretrained(
    ESM_MODEL,
    local_files_only=True
)

esm_model.eval()
esm_model.to(DEVICE)

print("Extracting ESM-2 embedding...")

esm_embedding = extract_embedding(
    esm_tokenizer,
    esm_model,
    sequence,
    prott5=False
)

print("ESM-2 embedding shape:", esm_embedding.shape)

# Free memory before loading ProtT5
del esm_model, esm_tokenizer
if DEVICE.type == "cuda":
    torch.cuda.empty_cache()


# ============================================================
# 2. ProtT5
# ============================================================

print("\n" + "=" * 50)
print("Loading ProtT5")
print("=" * 50)

prott5_tokenizer = AutoTokenizer.from_pretrained(
    PROTT5_MODEL,
    use_fast=False,
    local_files_only=True
)

prott5_model = T5EncoderModel.from_pretrained(
    PROTT5_MODEL,
    local_files_only=True
)

prott5_model.eval()
prott5_model.to(DEVICE)

print("Extracting ProtT5 embedding...")

prott5_embedding = extract_embedding(
    prott5_tokenizer,
    prott5_model,
    prott5_sequence,
    prott5=True
)

print("ProtT5 embedding shape:", prott5_embedding.shape)

# ============================================================
# 3. DISPLAY RESULTS
# ============================================================

def display_embedding(name, embedding):

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    print("Shape:", embedding.shape)
    print("First 10 values:", embedding[:10])

    print("Mean:", np.mean(embedding))
    print("Std:", np.std(embedding))
    print("Min:", np.min(embedding))
    print("Max:", np.max(embedding))

    print("All finite:", np.isfinite(embedding).all())



print("\nBoth models tested successfully!")


print("ESM-2:", esm_embedding.shape)
print("ProtT5:", prott5_embedding.shape)

display_embedding("ESM-2", esm_embedding)
display_embedding("ProtT5", prott5_embedding)

print("\n" + "=" * 50)
print("TEST COMPLETED")
print("=" * 50)