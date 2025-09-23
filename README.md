# Plant Classification Using Structural Decomposition and Machine Learning

This project implements a plant classification system that uses image processing and machine learning techniques to identify plants from their leaf images. The feature extraction is done using techniques such as Colour Mapping, Texture Analysis, Image Morphology, Shape Analysis, and Eigenvalue Transformation. Predictive models include neural networks (FFBP and RBF) and regression techniques (linear and logistic), with an accuracy of 86.67%.

---

## Project Files

- `ml.m`  
  MATLAB script containing the core image processing and machine learning algorithms to analyze leaf images and perform classification.

- `api.py`  
  Flask backend application to serve the prediction API. It handles image uploads from the frontend and invokes the classification logic.

- `web.html`  
  Frontend HTML page for user interface to upload leaf images and display classification results.

- `style.css`  
  CSS stylesheet for styling the frontend web page.

---

## Features

- Upload leaf images (PNG, JPG, JPEG, BMP) from the web interface.
- Image preprocessing and feature extraction using MATLAB algorithms.
- Plant classification using neural networks and regression models.
- Responsive and clean web frontend with real-time prediction display.
- Backend API built on Flask for handling requests and responses.

---

## Installation and Setup

### Prerequisites

- MATLAB (for running the core ML scripts and algorithms)
- Python 3.x
- Flask (`pip install flask`)
- Additional Python libraries (like `werkzeug` for secure filename handling)
- Dataset link: https://sourceforge.net/projects/flavia/files/Leaf%20Image%20Dataset/

### Steps to Run

1. Rename and organize files:  
   - Place `web.html` in the `templates` folder of the Flask project.  
   - Place `style.css` inside the `static` folder.  
   - Ensure `api.py` is in the project root directory.  
   - Keep the `ml.m` MATLAB code accessible to be called or used via MATLAB Engine API for Python or converted to a compatible Python script.

2. Run the Flask backend by executing:  
python api.py

text

3. Open your browser and go to:  
http://localhost:5000

text

4. Upload your leaf image and wait for the classification result.

---

## Usage Notes

- The MATLAB code can be integrated via MATLAB Engine API for Python or converted into a Python module for better seamless integration.
- Uploaded images are temporarily stored and removed after processing.
- Enhance the models or feature extraction logic inside `ml.m` for improved accuracy or new functionalities.

---

## License

This project is provided for academic and research purposes. Feel free to modify and extend the code with attribution.

---

## Contact

For further information or support, please contact the project maintainer.
