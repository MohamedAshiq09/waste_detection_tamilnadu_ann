import numpy as np
import cv2
from PIL import Image
import os
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical

class DataPreprocessor:
    """Utility class for preprocessing waste detection images."""

    def __init__(self, target_size=(128, 128)):
        """
        Initialize the data preprocessor.

        Args:
            target_size (tuple): Target size for resizing images (height, width)
        """
        self.target_size = target_size
        self.label_encoder = LabelEncoder()

    def preprocess_image(self, image_path):
        """
        Preprocess a single image for the ANN model.

        Args:
            image_path (str): Path to the image file

        Returns:
            numpy array: Preprocessed image array
        """
        # Load image using PIL
        image = Image.open(image_path)

        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Resize image
        image = image.resize(self.target_size)

        # Convert to numpy array
        image_array = np.array(image)

        # Normalize pixel values to [0, 1]
        image_array = image_array / 255.0

        return image_array

    def preprocess_batch(self, image_paths, labels=None):
        """
        Preprocess a batch of images.

        Args:
            image_paths (list): List of image file paths
            labels (list): List of corresponding labels (optional)

        Returns:
            tuple: (preprocessed_images, encoded_labels) or just preprocessed_images
        """
        preprocessed_images = []

        for path in image_paths:
            try:
                img_array = self.preprocess_image(path)
                preprocessed_images.append(img_array)
            except Exception as e:
                print(f"Error preprocessing {path}: {e}")
                continue

        preprocessed_images = np.array(preprocessed_images)

        if labels is not None:
            # Encode labels
            encoded_labels = self.label_encoder.fit_transform(labels)
            # Convert to one-hot encoding for categorical classification
            one_hot_labels = to_categorical(encoded_labels, num_classes=3)

            return preprocessed_images, one_hot_labels

        return preprocessed_images

    def augment_image(self, image_array):
        """
        Apply data augmentation to an image array.

        Args:
            image_array (numpy array): Input image array

        Returns:
            list: List of augmented image arrays
        """
        augmented_images = [image_array]  # Original image

        # Horizontal flip
        flipped = np.fliplr(image_array)
        augmented_images.append(flipped)

        # Add some brightness variations
        bright_factor = 1.2
        bright_image = np.clip(image_array * bright_factor, 0, 1)
        augmented_images.append(bright_image)

        dark_factor = 0.8
        dark_image = np.clip(image_array * dark_factor, 0, 1)
        augmented_images.append(dark_image)

        return augmented_images

    def create_synthetic_data(self, num_samples=1000):
        """
        Create synthetic training data (for demonstration purposes).

        Args:
            num_samples (int): Number of synthetic samples to create

        Returns:
            tuple: (images, labels)
        """
        print(f"Creating {num_samples} synthetic training samples...")

        images = []
        labels = []

        # Define color palettes for different waste levels
        clean_colors = [
            [0.9, 0.9, 0.9],  # Light gray (clean concrete)
            [0.8, 0.8, 0.8],  # Gray
            [0.95, 0.95, 0.95]  # Very light gray
        ]

        moderate_colors = [
            [0.7, 0.7, 0.7],  # Darker gray
            [0.6, 0.6, 0.6],  # Gray with some waste
            [0.65, 0.65, 0.65]  # Medium gray
        ]

        overflowing_colors = [
            [0.4, 0.4, 0.4],  # Dark gray (lots of waste)
            [0.3, 0.3, 0.3],  # Very dark
            [0.35, 0.35, 0.35]  # Dark with waste accumulation
        ]

        for i in range(num_samples):
            # Randomly select waste level
            waste_level = np.random.choice([0, 1, 2])  # 0: Clean, 1: Moderate, 2: Overflowing

            # Create base color based on waste level
            if waste_level == 0:
                base_color = clean_colors[np.random.randint(0, len(clean_colors))]
            elif waste_level == 1:
                base_color = moderate_colors[np.random.randint(0, len(moderate_colors))]
            else:
                base_color = overflowing_colors[np.random.randint(0, len(overflowing_colors))]

            # Create image with some noise and variation
            image = np.full((self.target_size[0], self.target_size[1], 3), base_color)

            # Add some random noise to simulate real-world conditions
            noise = np.random.normal(0, 0.1, image.shape)
            image = np.clip(image + noise, 0, 1)

            # Add some random darker spots to simulate waste accumulation
            if waste_level > 0:
                num_spots = np.random.randint(5, 20)
                for _ in range(num_spots):
                    x = np.random.randint(0, self.target_size[1])
                    y = np.random.randint(0, self.target_size[0])
                    spot_size = np.random.randint(3, 8)

                    # Create a darker spot
                    spot_color = np.array(base_color) * np.random.uniform(0.3, 0.7)
                    image[max(0, y-spot_size):min(self.target_size[0], y+spot_size),
                          max(0, x-spot_size):min(self.target_size[1], x+spot_size)] = spot_color

            images.append(image)
            labels.append(waste_level)

        return np.array(images), np.array(labels)

    def save_processed_data(self, images, labels, save_path='data/processed'):
        """
        Save preprocessed data for later use.

        Args:
            images: Preprocessed image arrays
            labels: Corresponding labels
            save_path (str): Directory to save data
        """
        os.makedirs(save_path, exist_ok=True)

        # Save images and labels
        np.save(os.path.join(save_path, 'images.npy'), images)
        np.save(os.path.join(save_path, 'labels.npy'), labels)

        print(f"Processed data saved to {save_path}")

    def load_processed_data(self, load_path='data/processed'):
        """
        Load previously saved processed data.

        Args:
            load_path (str): Directory to load data from

        Returns:
            tuple: (images, labels)
        """
        images = np.load(os.path.join(load_path, 'images.npy'))
        labels = np.load(os.path.join(load_path, 'labels.npy'))

        return images, labels
