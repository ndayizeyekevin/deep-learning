import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
import os

def create_model():
    """
    Create and compile the MobileNetV2-based model for binary classification.
    """
    base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = True  # Unfreeze the base model for fine-tuning

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    predictions = Dense(1, activation='sigmoid')(x)  # Binary classification

    model = Model(inputs=base_model.input, outputs=predictions)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), loss='binary_crossentropy', metrics=['accuracy'])  # Lower learning rate for fine-tuning
    return model

def load_data(dataset_dir='dataset', batch_size=32, img_size=(224, 224)):
    """
    Load and preprocess the dataset using ImageDataGenerator with aggressive augmentation.
    """
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        shear_range=0.2,
        brightness_range=[0.7, 1.3],
        fill_mode='nearest'
    )

    train_generator = train_datagen.flow_from_directory(
        dataset_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        subset='training'
    )

    val_generator = train_datagen.flow_from_directory(
        dataset_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        subset='validation'
    )

    return train_generator, val_generator

if __name__ == "__main__":
    # Load data
    train_generator, val_generator = load_data()

    # Save class indices for use at inference time
    try:
        import json
        with open('class_indices.json', 'w') as f:
            json.dump(train_generator.class_indices, f)
        print('Saved class indices to class_indices.json')
    except Exception as e:
        print('Warning: could not save class indices:', e)

    # Create model
    model = create_model()

    # Train the model with basic callbacks
    from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

    checkpoint = ModelCheckpoint('best_model.h5', save_best_only=True, monitor='val_loss')
    early = EarlyStopping(patience=4, restore_best_weights=True, monitor='val_loss')
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2)

    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=10,  # Adjust as needed
        callbacks=[checkpoint, early, reduce_lr]
    )

    # Save the final model and ensure best model is saved by checkpoint
    try:
        model.save("prescription_quality_model.h5")
        print("Model saved as prescription_quality_model.h5")
    except Exception as e:
        print('Warning: could not save final model:', e)

    # If checkpoint produced a better model, inform user
    if os.path.exists('best_model.h5'):
        print('Best model saved as best_model.h5')

    # Optionally save history for evaluation
    import pickle
    with open('history.pkl', 'wb') as f:
        pickle.dump(history.history, f)
    print("Training history saved as history.pkl")
