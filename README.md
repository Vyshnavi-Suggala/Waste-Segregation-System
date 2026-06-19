# Waste Segregation System using Deep Learning

## Project Overview

The Waste Segregation System is a web-based application that classifies waste images into different categories using a Convolutional Neural Network (CNN). The system helps in proper waste management by automatically identifying the type of waste from an uploaded image.

## Features

- Upload waste images through a web interface
- Automatic waste classification using Deep Learning
- Displays prediction result with confidence score
- User-friendly Flask web application
- Supports multiple waste categories

## Waste Categories

- Organic
- Recyclable
- Non-Recyclable

## Technologies Used

- Python
- Flask
- TensorFlow / Keras
- NumPy
- HTML
- CSS

## Project Structure
Waste-Segregation-System/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
│
├── dataset/
│   ├── ORGANIC/
│   ├── RECYCLABLE/
│   └── NON_RECYCLABLE/
│
├── templates/
│   ├── upload.html
│   └── result.html
│
├── static/
│   └── uploads/


## Dataset

The dataset used for training was collected from Kaggle.

Dataset Link:
(Add your Kaggle dataset link here)

## Model Training

The CNN model was trained using TensorFlow and Keras on waste image datasets.

To train the model:

```bash
python train_model.py
```

## Running the Application

1. Install dependencies

```bash
pip install -r requirements.txt
```

2. Run the Flask application

```bash
python app.py
```

3. Open your browser and visit:

```text
http://127.0.0.1:5000
```

## Note

The trained model file (`model.h5`) is not included in this repository because it exceeds GitHub's file size limits.

## Future Enhancements

- Real-time waste detection using webcam
- Mobile application integration
- More waste categories
- Cloud deployment

## Author

Vyshnavi Suggala

B.Tech Artificial Intelligence & Machine Learning

SRM Institute of Science and Technology
