😷 Face Mask Detection using CNN
A computer vision application that detects whether a person is wearing a face mask using a custom Convolutional Neural Network (CNN). Developed with TensorFlow/Keras and deployed via Streamlit for real-time image-based detection. Achieves ~90% training accuracy and ~85–90% validation accuracy on a balanced dataset from Kaggle.

🚀 Features
Custom CNN Model for binary classification (mask / no mask)

Streamlit Web App for interactive real-time predictions

Automated Preprocessing including resizing and normalization

Fast Inference (<100ms per image)

📁 Project Structure
bash
Copy
Edit
mask-detection/
├── app.py                 # Streamlit web application
├── main.py                 # Model training script
├── mask_model.h5           # Trained CNN model
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
└── data/
    ├── with_mask/          # Images with masks
    └── without_mask/       # Images without masks
🛠️ Installation
Clone the repository

bash
Copy
Edit
git clone https://github.com/Jahanrana804/mask-detection.git
cd mask-detection
Create a virtual environment (recommended)

bash
Copy
Edit
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
Install dependencies

bash
Copy
Edit
pip install -r requirements.txt
📊 Usage
Training the Model

bash
Copy
Edit
python main.py
Loads images from the data/ directory

Preprocesses and augments dataset

Trains CNN model

Saves trained model as mask_model.h5

Running the Web App

bash
Copy
Edit
streamlit run app.py
Open http://localhost:8501 in your browser

Upload an image

Get instant mask detection results

🧠 Model Details
Input: 128×128×3 RGB images

Architecture: Multiple convolutional + pooling layers

Output: Binary classification (mask / no mask)

Framework: TensorFlow 2.x + Keras

Optimizer: Adam

Loss: Sparse Categorical Crossentropy

📦 Requirements
Python 3.7+

TensorFlow 2.x

Streamlit

NumPy

OpenCV (cv2)

Pillow (PIL)

Matplotlib

🎯 Performance
Training Accuracy: ~90%

Validation Accuracy: ~85–90%

Inference Time: <100ms per image

Model Size: ~2MB

📸 Dataset
Balanced dataset from Kaggle:

People with masks & without masks

Various lighting conditions, angles, and mask types

Kaggle Dataset Link(https://www.kaggle.com/datasets/omkargurav/face-mask-dataset)

🚧 Limitations
Works best with frontal face images

Accuracy may drop in low-light or partial occlusion cases

🔮 Future Improvements
Real-time webcam detection

Mobile app deployment

Multi-face detection per image

Model optimization for edge devices

📚 Skills & Tools Used
Deep Learning: CNNs, TensorFlow, Keras

Computer Vision: OpenCV, Pillow

Web Deployment: Streamlit

Data Handling: NumPy, Pandas

Visualization: Matplotlib

🙏 Acknowledgments
Dataset: Kaggle contributors

Frameworks: TensorFlow, Streamlit

Tutorial inspiration:(https://www.youtube.com/watch?v=-6K6-qQrIWc&t=4451s)

👨‍💻 Author
Jahanzaib Rana – AI Intern
GitHub: @Jahanrana804

⭐ If you found this project useful, consider giving it a star!