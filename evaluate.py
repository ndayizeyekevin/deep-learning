import matplotlib.pyplot as plt
import pickle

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
    # Example usage: Load history from a pickle file if saved
    with open('history.pkl', 'rb') as f:
        history = pickle.load(f)
    plot_history(history)

    # For now, placeholder
    print("Run this script after training to plot history. Pass the history object or load from file.")
