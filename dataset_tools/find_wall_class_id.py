file_path = (
    "datasets/ade20k/"
    "ADEChallengeData2016/"
    "objectInfo150.txt"
)

with open(file_path, "r") as file:

    lines = file.readlines()

print("\nSEARCHING FOR WALL LABELS:\n")

for line in lines:

    if "wall" in line.lower():

        print(line.strip()) 