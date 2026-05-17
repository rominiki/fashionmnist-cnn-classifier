import sys
import os
import numpy as np
from PIL import Image
from collections import Counter


def load_images(image_dir):
    files = [f for f in os.listdir(image_dir) if f.endswith('.png')]
    files.sort()
    print(f"Found {len(files)} image files")

    labels = []
    image_list = []

    for img_file in files:
        label = int(img_file.split('-')[0])
        img_path = os.path.join(image_dir, img_file)
        img = Image.open(img_path)
        img_array = np.array(img)

        image_list.append(img_array)
        labels.append(label)

    X = np.array(image_list)
    T = np.array(labels)

    return X, T


def remove_horizontal_lines(img):
    img = img.copy()

    white_rows = np.all(img == 255, axis=1)

    valid = white_rows.copy()
    valid[0] = False
    valid[-1] = False

    rows = np.where(valid)[0]

    img[rows] = ((img[rows - 1] + img[rows + 1]) / 2)

    return img


def fix_brightness(img, target_mean=127):
    mask = img > 0
    if not np.any(mask):
        return img

    current_mean = img[mask].mean()
    factor = target_mean / current_mean
    return np.clip(img * factor, 0, 255)


def main():
    if len(sys.argv) != 7:
        print("\nEnter correct number of arguments")
        sys.exit(1)

    image_dir = sys.argv[1]
    height = int(sys.argv[2])
    width = int(sys.argv[3])
    channels = int(sys.argv[4])
    npz_output = sys.argv[5]
    correct_flag = int(sys.argv[6])

    if not os.path.isdir(image_dir):
        print(f"ERROR: Directory '{image_dir}' does not exist!")
        sys.exit(1)

    X, T = load_images(image_dir)

    if correct_flag == 1:

        print("\nRemoving horizontal lines ...")
        for i in range(len(X)):
            X[i] = remove_horizontal_lines(X[i])

        print(f"Removed horizontal lines")

        print("\nApplying brightness correction...")
        for idx in range(len(X)):
            X[idx] = fix_brightness(X[idx], target_mean=127)
        print(f"Corrected all images brightness")

        print("\nBalancing Classes...")
        label_counts = Counter(T)
        avg_count = len(X) // len(label_counts)

        new_images = []
        new_labels = []

        for label, count in label_counts.items():
            if count < avg_count :
                needed = avg_count - count
                print(f"Class {label} needs {needed} more samples)")

                class_indices = np.where(T == label)[0]
                for i in range(needed):

                    idx = np.random.choice(class_indices)
                    img = X[idx].copy()
                    noise = np.random.normal(0, 3, img.shape)
                    img = np.clip(img + noise, 0, 255)

                    new_images.append(img)
                    new_labels.append(label)

        if len(new_images) > 0:
            X = np.concatenate([X, np.array(new_images)], axis=0)
            T = np.concatenate([T, np.array(new_labels)])
            print(f"Total samples after balancing: {len(X):,}")
        else:
            print("Classes are already balanced")

        print("\nShuffling data...")
        indices = np.random.permutation(len(X))
        X = X[indices]
        T = T[indices]
        print("Data shuffled")

    else:
        print("\nSkipping correction")

    print("\nNormalizing data...")
    X = X / 255.0

    print(f"\nSaving to: {npz_output}")
    np.savez(npz_output, X=X, T=T)
    print(f"Saved successfully!")


if __name__ == "__main__":
    main()