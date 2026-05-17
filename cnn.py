import sys
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt


WEIGHTS_FILE_CNN = "cnn.weights.h5"

def build_model(input_shape, num_classes):
    model = tf.keras.Sequential()

    model.add(tf.keras.layers.Conv2D(32, 3, activation="relu", input_shape=input_shape))
    model.add(tf.keras.layers.MaxPool2D())
    model.add(tf.keras.layers.Dropout(0.25))

    model.add(tf.keras.layers.Conv2D(64, 3, activation="relu"))
    model.add(tf.keras.layers.MaxPool2D())
    model.add(tf.keras.layers.Dropout(0.25))

    model.add(tf.keras.layers.Flatten())

    model.add(tf.keras.layers.Dense(128, activation="relu"))
    model.add(tf.keras.layers.Dropout(0.5))
    model.add(tf.keras.layers.Dense(num_classes))
    model.add(tf.keras.layers.Softmax())

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=tf.keras.losses.CategoricalCrossentropy(),
        metrics=[tf.keras.metrics.CategoricalAccuracy()],
    )

    return model


def confusion_matrix(y_true, y_pred, num_classes):
    cm = np.zeros((num_classes, num_classes))
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def plot_confusion_matrix(cm, class_names, filename):
    plt.figure(figsize=(6, 6))
    plt.imshow(cm, cmap='Blues')
    plt.title("Confusion Matrix")
    plt.colorbar()

    plt.xticks(range(len(class_names)), class_names)
    plt.yticks(range(len(class_names)), class_names)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")

    for i in range(len(cm)):
        for j in range(len(cm)):
            plt.text(j, i, str(cm[i, j]),
                     ha="center", va="center")

    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Enter correct number of arguments")
        sys.exit(1)

    npz_file = sys.argv[1]
    mode = sys.argv[2]

    data = np.load(npz_file)
    X = data["X"]
    T = data["T"]

    if X.ndim == 3:
        X = X[..., np.newaxis]

    num_classes = int(np.max(T)) + 1
    T = tf.keras.utils.to_categorical(T, num_classes)


    if mode == "train":
        N = X.shape[0]
        idx = np.random.permutation(N)
        split = int(0.8 * N)

        train_idx = idx[:split]
        test_idx = idx[split:]

        X_train, T_train = X[train_idx], T[train_idx]
        X_test, T_test = X[test_idx], T[test_idx]

        model = build_model(X.shape[1:], num_classes)

        model.summary()

        model.fit(X_train, T_train,
                  epochs=10,
                  batch_size=100,
                  validation_data=(X_test, T_test))

        print("\nEvaluation on test data:")
        model.evaluate(X_test, T_test)

        weights_file = WEIGHTS_FILE_CNN
        model.save_weights(weights_file)

        y_true = np.argmax(T_test, axis=1)
        y_pred = np.argmax(model.predict(X_test), axis=1)
        cm = confusion_matrix(y_true, y_pred, num_classes)

        print("Confusion matrix:\n", cm)

        class_names = list(range(num_classes))
        plot_confusion_matrix(
            cm,
            class_names,
            filename="cm/confusion_matrix_train.png"
        )

        print("Saved confusion matrix to cm/confusion_matrix_train.png")


    elif mode == "test":

        model = build_model(X.shape[1:], num_classes)

        weights_file = WEIGHTS_FILE_CNN
        model.load_weights(weights_file)

        print("\nEvaluation on test data:")
        model.evaluate(X, T)

        y_true = np.argmax(T, axis=1)
        y_pred = np.argmax(model.predict(X), axis=1)
        cm = confusion_matrix(y_true, y_pred, num_classes)

        print("Confusion matrix:\n", cm)

        class_names = list(range(num_classes))
        plot_confusion_matrix(
            cm,
            class_names,
            filename="cm/confusion_matrix_test.png"
        )

        print("Saved confusion matrix to cm/confusion_matrix_test.png")

    else:
        print("Second argument must be 'train' or 'test'")
        sys.exit(1)