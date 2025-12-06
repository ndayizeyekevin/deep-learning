import matplotlib.pyplot as plt
import pickle
import sys


def plot_history(history):
    """
    Plot training and validation accuracy and loss.
    Assumes history is a Keras History object or a dict with keys: 'accuracy', 'val_accuracy', 'loss', 'val_loss'
    """
    # If history is a dict (e.g., loaded from file), use it directly
    if isinstance(history, dict):
        acc = history.get('accuracy', [])
        val_acc = history.get('val_accuracy', [])
        loss = history.get('loss', [])
        val_loss = history.get('val_loss', [])
    else:
        # Assuming Keras History object
        acc = history.history['accuracy']
        val_acc = history.history['val_accuracy']
        loss = history.history['loss']
        val_loss = history.history['val_loss']

    epochs = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc, 'bo-', label='Training accuracy')
    plt.plot(epochs, val_acc, 'ro-', label='Validation accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, 'bo-', label='Training loss')
    plt.plot(epochs, val_loss, 'ro-', label='Validation loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.show()

if __name__ == "__main__":
    # Accept optional history file path as first argument
    hist_file = 'history_v2.pkl'
    if len(sys.argv) > 1:
        hist_file = sys.argv[1]

    try:
        with open(hist_file, 'rb') as f:
            history = pickle.load(f)
    except FileNotFoundError:
        print(f"History file not found: {hist_file}")
        sys.exit(1)

    # If history was saved from model.fit() as history.history (a dict), use it directly
    if isinstance(history, dict):
        hist_dict = history
    else:
        # Could be the Keras History object
        hist_dict = getattr(history, 'history', {})

    # Print final metrics if available
    def final_metric(name):
        vals = hist_dict.get(name, [])
        return vals[-1] if len(vals) > 0 else None

    train_acc = final_metric('accuracy')
    val_acc = final_metric('val_accuracy')
    train_loss = final_metric('loss')
    val_loss = final_metric('val_loss')

    if train_acc is not None:
        print(f"Final Training Accuracy: {train_acc:.4f} ({train_acc*100:.2f}%)")
    if val_acc is not None:
        print(f"Final Validation Accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)")
    if train_loss is not None:
        print(f"Final Training Loss: {train_loss:.4f}")
    if val_loss is not None:
        print(f"Final Validation Loss: {val_loss:.4f}")

    plot_history(hist_dict)
    print("Run this script after training to plot history. Pass the history object or load from file.")
