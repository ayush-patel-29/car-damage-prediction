# Car Damage Prediction

![Damage Prediction app preview](assets/DamagePrediction.png)

A Streamlit application for predicting vehicle damage from uploaded images using a trained PyTorch model.

## Features

- Upload a car image through a Streamlit interface.
- Classify front/rear breakage, crushed, and normal damage categories.
- Run inference with a saved PyTorch ResNet model.

## Project Structure

```text
damage-prediction/
├── assets/
│   └── DamagePrediction.png
├── streamlit-app/
│   ├── model/
│   │   └── saved_model_2.pth
│   ├── app.py
│   └── model_helper.py
├── training/
│   ├── damage_prediction.ipynb
│   └── dataset/              # ignored by Git
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the App

```bash
streamlit run streamlit-app/app.py
```

## Notes

- The `training/` directory can be pushed, but dataset/image folders inside it are ignored by Git.
- The app expects the saved model at `streamlit-app/model/saved_model_2.pth`.
- The README preview image uses `assets/DamagePrediction.png`.
