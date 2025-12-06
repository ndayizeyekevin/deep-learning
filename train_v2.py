import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import os
import json
import pickle

def create_model_improved():
    """
    Create improved MobileNetV2-based model with frozen base + dropout + regularization.
    """
    base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    
    # FREEZE the base model - don't fine-tune it
    base_model.trainable = False
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    
    # Add dropout and dense layers with regularization
    x = Dense(256, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = Dropout(0.4)(x)
    
    x = Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = Dropout(0.3)(x)
    
    predictions = Dense(1, activation='sigmoid')(x)  # Binary classification
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    # Compile with slightly higher learning rate since we're only training top layers
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

def load_data(dataset_dir='dataset', batch_size=32, img_size=(224, 224)):
    """
    Load and preprocess the dataset with aggressive augmentation.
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
    print("=" * 60)
    print("Training improved model: Frozen base + Dropout + L2 regularization")
    print("=" * 60)
    
    # Load data
    train_generator, val_generator = load_data()

    # Save class indices for use at inference time
    try:
        with open('class_indices.json', 'w') as f:
            json.dump(train_generator.class_indices, f)
        print('✓ Saved class indices to class_indices.json')
    except Exception as e:
        print('Warning: could not save class indices:', e)

    # Create improved model
    model = create_model_improved()
    print('✓ Model created with frozen base + dropout + L2 regularization')

    # Define callbacks
    checkpoint = ModelCheckpoint('best_model_v2.h5', save_best_only=True, monitor='val_loss', verbose=1)
    early = EarlyStopping(patience=5, restore_best_weights=True, monitor='val_loss', verbose=1)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, verbose=1)

    # Train the model
    print('\n' + '=' * 60)
    print('Starting training...')
    print('=' * 60 + '\n')
    
    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=20,  # Increased from 10 to 20
        callbacks=[checkpoint, early, reduce_lr]
    )

    # Save the final model
    try:
        model.save("prescription_quality_model_v2.h5")
        print("\n✓ Final model saved as prescription_quality_model_v2.h5")
    except Exception as e:
        print('Warning: could not save final model:', e)

    # Report best model
    if os.path.exists('best_model_v2.h5'):
        print('✓ Best model saved as best_model_v2.h5')

    # Save training history
    try:
        with open('history_v2.pkl', 'wb') as f:
            pickle.dump(history.history, f)
        print('✓ Training history saved as history_v2.pkl')
    except Exception as e:
        print('Warning: could not save history:', e)

    # Print final metrics
    print('\n' + '=' * 60)
    print('TRAINING SUMMARY')
    print('=' * 60)
    final_train_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    final_train_loss = history.history['loss'][-1]
    final_val_loss = history.history['val_loss'][-1]
    
    print(f'Final Training Accuracy: {final_train_acc:.4f} ({final_train_acc*100:.2f}%)')
    print(f'Final Validation Accuracy: {final_val_acc:.4f} ({final_val_acc*100:.2f}%)')
    print(f'Final Training Loss: {final_train_loss:.4f}')
    print(f'Final Validation Loss: {final_val_loss:.4f}')
    print('=' * 60)
