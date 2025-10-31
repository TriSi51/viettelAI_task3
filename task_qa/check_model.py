# pip install transformers accelerate torch --upgrade
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "Qwen/Qwen2.5-3B-Instruct"

def translate_to_vi(text: str) -> str:
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"                     # IMPORTANT for decoder-only models
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        torch_dtype="auto",
        device_map="auto"
    ).eval()

    # Simple, explicit prompt: translate to Vietnamese ONLY.
    messages = [
        {"role": "system", "content": "You are a translation assistant. Reply in Vietnamese only."},
        {"role": "user", "content": f"Translate the following sentence into Vietnamese, keeping technical terms as-is if needed:\n\n{text}"}
    ]

    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok([prompt], return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            temperature=0.0,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )

    # Decode only the generated part
    gen_ids = out[0][inputs.input_ids.shape[1]:]
    vi = tok.decode(gen_ids, skip_special_tokens=True).strip()
    return vi

if __name__ == "__main__":
    s = "Văn bản Public_182 tóm tắt các loại tấn công DoS/DDoS mà không phân析后果或差异。."
    print(translate_to_vi(s))
