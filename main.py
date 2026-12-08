import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

bundle = joblib.load("model.joblib")
prep = bundle["prep"]            # ColumnTransformer (final_prep)
models = bundle["models"]        # {"xgb": ..., "lgb": ..., "cat": ...}
meta = bundle["meta"]            # LogisticRegression поверх трёх моделей
selected = bundle["selected"]    # порядок моделей для мета-модели
THRESHOLD = bundle["threshold"]  # порог, подобранный по OOF F1
COLUMNS = bundle["columns"]      # колонки x в том же порядке, что при обучении

EXAMPLE = {
    "hotel": "City Hotel",
    "lead_time": 45,
    "arrival_date_week_number": 27,
    "arrival_date_day_of_month": 12,
    "stays_in_weekend_nights": 1,
    "stays_in_week_nights": 2,
    "adults": 2,
    "children": 0,
    "babies": 0,
    "meal": "BB",
    "country": "PRT",
    "market_segment": "Online TA",
    "is_repeated_guest": 0,
    "previous_cancellations": 0,
    "previous_bookings_not_canceled": 0,
    "reserved_room_type": "A",
    "booking_changes": 0,
    "deposit_type": "No Deposit",
    "agent": 9,
    "days_in_waiting_list": 0,
    "customer_type": "Transient",
    "adr": 95.0,
    "required_car_parking_spaces": 0,
    "total_of_special_requests": 1,
}


class Booking(BaseModel):

    hotel: str
    lead_time: int = Field(ge=0, lt=600)  # в обучении были брони только с lead_time < 600
    arrival_date_week_number: int
    arrival_date_day_of_month: int
    stays_in_weekend_nights: int = Field(ge=0)
    stays_in_week_nights: int = Field(ge=0)
    adults: int
    children: int
    babies: int
    meal: str
    country: str = "PRT"  # в ноутбуке пропуски country заполнялись "PRT"
    market_segment: str
    is_repeated_guest: int
    previous_cancellations: int
    previous_bookings_not_canceled: int
    reserved_room_type: str
    booking_changes: int
    deposit_type: str
    agent: float = 0  # в ноутбуке пропуски agent заполнялись нулём
    days_in_waiting_list: int
    customer_type: str
    adr: float = Field(ge=0, lt=5000)  # в обучении были 0 <= adr < 5000
    required_car_parking_spaces: int
    total_of_special_requests: int

    model_config = {"json_schema_extra": {"example": EXAMPLE}}


def to_frame(b: Booking) -> pd.DataFrame:
    row = b.model_dump()
    row["total_night"] = row.pop("stays_in_weekend_nights") + row.pop("stays_in_week_nights")
    row["adr_zero"] = int(row["adr"] == 0)
    return pd.DataFrame([row])[COLUMNS]


def predict_proba(df: pd.DataFrame) -> float:
    X = prep.transform(df)
    base = pd.DataFrame({name: m.predict_proba(X)[:, 1] for name, m in models.items()})
    return float(meta.predict_proba(base[selected])[:, 1][0])
predict_proba(to_frame(Booking(**EXAMPLE)))

app = FastAPI(title="Hotel cancellation API")

@app.post("/predict")
def predict(booking: Booking):
    p = predict_proba(to_frame(booking))
    return {
        "cancel_probability": round(p, 4),
        "will_cancel": p >= THRESHOLD,
        "threshold": round(THRESHOLD, 2),
    }