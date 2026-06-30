import os

print("Searching for the missing X-ray...")
target_image = "00003683_001.png"
search_directory = r"C:\Users\beher\PycharmProjects\medical-image-diagnosis-xai\data"

found = False
for root, dirs, files in os.walk(search_directory):
    if target_image in files:
        print("\n[✓] FOUND IT! Copy the exact path below:")
        print("-" * 50)
        print(root)
        print("-" * 50)
        found = True
        break

if not found:
    print("\n[X] The image is not anywhere inside your data folder. The download or unzip might have failed/been incomplete.")