import json

with open("../grouped_kfold_splits100626_2.json", "r",  encoding="utf-8-sig") as f:
    data = json.load(f)

print(len(data))

for i in range(5):
    print(len(data[list(data.keys())[i]]["Train"]))
    print(len(data[list(data.keys())[i]]["Val"]))

