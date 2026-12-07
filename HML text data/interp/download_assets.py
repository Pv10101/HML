from huggingface_hub import snapshot_download, hf_hub_download

MODEL_REPO = "unsloth/gemma-3-270m-it"
SAE_REPO = "google/gemma-scope-2-270m-it"
SAE_ID = "resid_post/layer_12_width_16k_l0_medium"

if __name__ == "__main__":
    p = snapshot_download(MODEL_REPO, allow_patterns=["*.json", "*.safetensors", "tokenizer.model", "*.jinja"])
    print("model ->", p)
    for f in ("config.json", "params.safetensors"):
        print("sae ->", hf_hub_download(SAE_REPO, f"{SAE_ID}/{f}"))
