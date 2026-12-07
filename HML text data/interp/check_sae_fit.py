import torch

from common import JumpReLUSAE, decoder_layers, load_model

TEXT = ("Raymond walked very briskly onto the school grounds. Susan Hebb went by on her bike "
        "and said to Raymond, hello, in a pleasant tone. Raymond walked toward the corner of the "
        "school, carrying his jacket. Susan fell in step behind him.")

model, tok = load_model()
sae = JumpReLUSAE()
msgs = [{"role": "user", "content": TEXT}]
ids = tok(tok.apply_chat_template(msgs, tokenize=False), return_tensors="pt", add_special_tokens=False)["input_ids"]
raw = tok(TEXT, return_tensors="pt")["input_ids"]
for name, x_ids in (("chat", ids), ("plain", raw)):
    out = model(input_ids=x_ids, output_hidden_states=True)
    hs = out.hidden_states
    for label, h in (("hidden_states[13] (= layers.12 output)", hs[13][0]), ("hidden_states[12]", hs[12][0])):
        x = h[1:]
        f = sae.encode(x)
        xh = sae.decode(f)
        rel = ((x - xh) ** 2).sum(1) / (x ** 2).sum(1)
        cos = torch.nn.functional.cosine_similarity(x, xh, dim=1)
        fvu = ((x - xh) ** 2).sum() / ((x - x.mean(0)) ** 2).sum()
        print(f"{name:5s} {label:40s} norm~{x.norm(dim=1).median():8.1f} relMSE={rel.median():.3f} "
              f"cos={cos.median():.3f} FVU={fvu:.3f} L0={(f > 0).sum(1).float().mean():.1f}")
