import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.optimizers import Adam
import numpy as np

class WasteDetectionANN:
    def __init__(self, input_shape=(128, 128, 3), num_classes=3):
        """
        Initialize the ANN model for waste detection.

        Args:
            input_shape (tuple): Shape of input images (height, width, channels)
            num_classes (int): Number of classification classes (3: Clean, Moderate, Overflowing)
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = self._build_model()

    def _build_model(self):
        """
        Build the ANN architecture:
        Input: 128x128x3 image flattened to 49152 neurons
        Hidden Layer 1: 512 neurons (ReLU)
        Hidden Layer 2: 128 neurons (ReLU)
        Output Layer: 3 neurons (Softmax)
        """
        model = Sequential([
            # Input layer - flatten the 128x128x3 image
            Flatten(input_shape=self.input_shape, name='flatten_input'),

            # Hidden Layer 1: 512 neurons with ReLU activation
            Dense(512, activation='relu', name='hidden_layer_1'),
            Dropout(0.3, name='dropout_1'),  # Dropout for regularization

            # Hidden Layer 2: 128 neurons with ReLU activation
            Dense(128, activation='relu', name='hidden_layer_2'),
            Dropout(0.2, name='dropout_2'),  # Dropout for regularization

            # Output Layer: 3 neurons with Softmax activation
            Dense(self.num_classes, activation='softmax', name='output_layer')
        ])

        # Compile the model
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        return model

    def train(self, X_train, y_train, X_val=None, y_val=None, epochs=50, batch_size=32):
        """
        Train the ANN model.

        Args:
            X_train: Training images
            y_train: Training labels (one-hot encoded)
            X_val: Validation images (optional)
            y_val: Validation labels (optional)
            epochs: Number of training epochs
            batch_size: Batch size for training
        """
        print(f"Training ANN model for {epochs} epochs...")

        # Training callbacks
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            )
        ]

        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val) if X_val is not None and y_val is not None else None,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )

        return history

    def predict(self, image):
        """
        Predict waste level from a single image.

        Args:
            image: Input image (can be numpy array or path to image)

        Returns:
            dict: Prediction result with class and confidence
        """
        # Preprocess the image if it's a file path
        if isinstance(image, str):
            processed_image = self._preprocess_image(image)
        else:
            processed_image = image

        # Make prediction
        prediction = self.model.predict(processed_image, verbose=0)

        # Get the class with highest probability
        class_idx = np.argmax(prediction[0])
        confidence = float(prediction[0][class_idx])

        # Map class index to label
        class_labels = ['Clean', 'Moderate', 'Overflowing']
        predicted_class = class_labels[class_idx]

        return {
            'prediction': predicted_class,
            'confidence': confidence,
            'probabilities': {
                'Clean': float(prediction[0][0]),
                'Moderate': float(prediction[0][1]),
                'Overflowing': float(prediction[0][2])
            }
        }

    def _preprocess_image(self, image_path):
        """
        Preprocess a single image for prediction.

        Args:
            image_path: Path to the image file

        Returns:
            numpy array: Preprocessed image ready for prediction
        """
        from tensorflow.keras.preprocessing.image import load_img, img_to_array

        # Load and resize image
        img = load_img(image_path, target_size=(128, 128))
        img_array = img_to_array(img)

        # Normalize pixel values to [0, 1]
        img_array = img_array / 255.0

        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)

        return img_array

    def save_model(self, filepath):
        """Save the trained model to disk."""
        self.model.save(filepath)
        print(f"Model saved to {filepath}")

    def load_model(self, filepath):
        """Load a trained model from disk."""
        self.model = tf.keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")

    def summary(self):
        """Print model summary."""
        print("\n" + "="*50)
        print("ANN MODEL SUMMARY")
        print("="*50)
        self.model.summary()
        print("="*50)

# Example usage
if __name__ == "__main__":
    # Create model instance
    waste_detector = WasteDetectionANN()

    # Print model summary
    waste_detector.summary()

    # Example of how to use for prediction (when you have an image)
    # result = waste_detector.predict("path/to/garbage_image.jpg")
    # print(f"Prediction: {result['prediction']} (Confidence: {result['confidence']:.2f})")
