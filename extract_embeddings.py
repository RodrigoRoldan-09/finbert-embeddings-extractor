
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
import numpy as np
import sys
import os

# Ensure hf:// schema is supported (requires huggingface_hub and pyarrow/fastparquet)
# If running this locally, you might need: pip install pandas pyarrow transformers torch huggingface_hub

def get_embeddings(texts, tokenizer, model, device, batch_size=32):
    """
    Extracts the [CLS] token embedding (768 dim) for a list of texts using FinBERT.
    """
    all_embeddings = []
    
    # Process in batches to manage memory
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        
        # Tokenize
        encoded_input = tokenizer(
            batch, 
            padding=True, 
            truncation=True, 
            return_tensors='pt', 
            max_length=512
        ).to(device)
        
        # Inference
        with torch.no_grad():
            output = model(**encoded_input)
            
        # Extract [CLS] token embedding (index 0)
        # Shape: (batch_size, hidden_size) = (batch_size, 768)
        cls_embeddings = output.last_hidden_state[:, 0, :].cpu().numpy()
        
        all_embeddings.extend(cls_embeddings)
        
        if (i // batch_size) % 10 == 0:
            print(f"Processed batch {i // batch_size} / {len(texts) // batch_size}")
            
    return all_embeddings

def process_dataset(name, file_path_suffix):
    print(f"\n--- Processing {name} ---")
    
    # 1. Load Data
    url = f"hf://datasets/TheFinAI/CLEF_Task3_Trading/{file_path_suffix}"
    print(f"Loading data from: {url}")
    try:
        df = pd.read_parquet(url)
        print(f"Successfully loaded {len(df)} rows.")
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # 2. Setup Model
    model_name = "./finbert_model"
    # Check if model exists locally, fallback if not (though we are downloading manually now)
    if not os.path.exists(os.path.join(model_name, "config.json")):
        print(f"Local model not found at {model_name}, falling back to ProsusAI/finbert")
        model_name = "ProsusAI/finbert"
    
    print(f"Loading model: {model_name}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name) # AutoModel loads base BERT (no classification head)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model.to(device)
    model.eval()

    # 3. Process
    # Identify the text column
    text_col = 'text' 
    if text_col not in df.columns:
        # Fallback: find first string column
        for col in df.columns:
            if pd.api.types.is_string_dtype(df[col]):
                text_col = col
                break
    print(f"Using column '{text_col}' for text content.")

    texts = df[text_col].tolist()
    
    print("Extracting embeddings...")
    embeddings = get_embeddings(texts, tokenizer, model, device)
    
    # 4. Save
    # Add embeddings as a column. Parquet handles lists/arrays well.
    # Convert numpy arrays to lists for better compatibility if needed, but numpy array column is fine in parquet usually.
    # Let's keep them as lists of floats to be safe and standard.
    df['embedding'] = [e.tolist() for e in embeddings]
    
    output_filename = f"{name}_embeddings.parquet"
    df.to_parquet(output_filename)
    print(f"Saved {len(df)} rows with embeddings to {output_filename}")
    
    # Verification
    print("Verification: First embedding shape:", len(df['embedding'].iloc[0])) # Should be 768

if __name__ == "__main__":
    splits = {
        'BTC': 'data/BTC-00000-of-00001.parquet',
        'TSLA': 'data/TSLA-00000-of-00001.parquet'
    }
    
    for name, suffix in splits.items():
        process_dataset(name, suffix)
