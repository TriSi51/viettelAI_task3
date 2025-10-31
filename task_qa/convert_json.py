import json, sys
inp, outp = "/raid/ltnghia02/working/project/output_data_nli.jsonl", "/raid/ltnghia02/working/project/output_data_nli.json"
arr = [json.loads(l) for l in open(inp, encoding="utf-8") if l.strip()]
json.dump(arr, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=4)
print("wrote:", outp)