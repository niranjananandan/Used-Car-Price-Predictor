from flask import Flask, render_template, request
import pandas as pd
import joblib
import os


# ============================================================
# PROJECT PATHS
# ============================================================

# Project root directory
BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

# Templates folder
TEMPLATE_DIR = os.path.join(
    BASE_DIR,
    "templates"
)

# Data folder
DATA_DIR = os.path.join(
    BASE_DIR,
    "data"
)

# Models folder
MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)


# ============================================================
# FLASK APP
# ============================================================

app = Flask(
    __name__,
    template_folder=TEMPLATE_DIR
)


# ============================================================
# MODEL PATHS
# ============================================================

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "final_model.pkl"
)

PREPROCESSOR_PATH = os.path.join(
    MODEL_DIR,
    "preprocessor.pkl"
)


# ============================================================
# LOAD TRAINED MODEL AND PREPROCESSOR
# ============================================================

model = joblib.load(MODEL_PATH)

preprocessor = joblib.load(
    PREPROCESSOR_PATH
)


# ============================================================
# LOAD CAR NAMES FROM DATASET
# ============================================================

DATA_PATH = os.path.join(
    DATA_DIR,
    "eda_used_cars.csv"
)

car_df = pd.read_csv(
    DATA_PATH
)

car_names = sorted(
    car_df["Name"]
    .dropna()
    .astype(str)
    .unique()
    .tolist()
)


# ============================================================
# HOME ROUTE
# ============================================================

@app.route(
    "/",
    methods=["GET", "POST"]
)
def home():

    predicted_price = None

    if request.method == "POST":

        # ----------------------------------------------------
        # GET FORM VALUES
        # ----------------------------------------------------

        name = request.form.get(
            "name",
            ""
        ).strip()

        location = request.form.get(
            "location",
            ""
        )

        kilometers_driven = float(
            request.form.get(
                "kilometers_driven",
                0
            )
        )

        fuel_type = request.form.get(
            "fuel_type",
            ""
        )

        transmission = request.form.get(
            "transmission",
            ""
        )

        owner_type = request.form.get(
            "owner_type",
            ""
        )

        mileage = float(
            request.form.get(
                "mileage",
                0
            )
        )

        engine = float(
            request.form.get(
                "engine",
                0
            )
        )

        power = float(
            request.form.get(
                "power",
                0
            )
        )

        seats = float(
            request.form.get(
                "seats",
                0
            )
        )

        car_age = float(
            request.form.get(
                "car_age",
                0
            )
        )


        # ----------------------------------------------------
        # EXTRACT BRAND
        # ----------------------------------------------------

        if name:

            brand = name.split()[0]

        else:

            brand = ""


        # ----------------------------------------------------
        # CREATE INPUT DATAFRAME
        # ----------------------------------------------------

        input_data = pd.DataFrame({
            "Name": [name],
            "Location": [location],
            "Kilometers_Driven": [
                kilometers_driven
            ],
            "Fuel_Type": [fuel_type],
            "Transmission": [
                transmission
            ],
            "Owner_Type": [owner_type],
            "Mileage": [mileage],
            "Engine": [engine],
            "Power": [power],
            "Seats": [seats],
            "Car_Age": [car_age],
            "Brand": [brand]
        })


        # ----------------------------------------------------
        # PREPROCESS INPUT
        # ----------------------------------------------------

        input_processed = (
            preprocessor.transform(
                input_data
            )
        )


        # ----------------------------------------------------
        # MAKE PREDICTION
        # ----------------------------------------------------

        predicted_price = model.predict(
            input_processed
        )[0]


        # ----------------------------------------------------
        # SAFETY CHECK
        # ----------------------------------------------------

        predicted_price = max(
            0,
            float(predicted_price)
        )


    # --------------------------------------------------------
    # RENDER HTML
    # --------------------------------------------------------

    return render_template(
        "index.html",
        predicted_price=predicted_price,
        car_names=car_names
    )


# ============================================================
# RUN FLASK APP
# ============================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )