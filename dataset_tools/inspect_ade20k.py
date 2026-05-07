import os

dataset_path = "datasets/ade20k/ADEChallengeData2016"

print("\nDATASET CONTENTS:\n")

for item in os.listdir(dataset_path):
    print(item) 