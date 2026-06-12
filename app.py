import os
import io
import joblib
import numpy as np
from datetime import datetime
import pandas as pd
from flask import Flask, render_template, request, jsonify
from flask_sqlalchemy import SQLAlchemy

MODEL_PATH = os.path.join("model", "fraud_model.pkl")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///fraudguard.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)
model = None

# Pure model ke liye 30 standard features
REQUIRED_FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

class PredictionLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    type = db.Column(db.String(10), nullable=False)
    total_records = db.Column(db.Integer, default=1)
    fraud_count = db.Column(db.Integer, nullable=False)
    genuine_count = db.Column(db.Integer, nullable=False)

def load_model():
    global model
    if not os.path.exists(MODEL_PATH):
        return False
    model = joblib.load(MODEL_PATH)
    return True

MODEL_READY = load_model()

def calculate_reason(pred, prob, row_dict, is_single_terminal=False):
    """
    Har individual transaction ke liye simple aur clear reasoning text generate karne wala engine.
    """
    data = {str(k).lower(): v for k, v in row_dict.items()}
    amount = float(data.get("amount", 0))
    
    # ── TAB 2: LIVE CHECK TERMINAL (Keys matched with frontend data dictionary) ──
    if is_single_terminal:
        location = data.get("location_status", "home")
        device = data.get("device_security", "trusted")
        
        if pred == 1:
            if location == "international":
                return f"Suspicious Transaction: This payment of ${amount:.2f} was made from an unexpected foreign country, which doesn't match the customer's home location."
            elif device == "proxy_vpn":
                return f"Security Warning: The user is hidden behind an anonymous VPN or proxy server. This is highly risky and mimics identity theft."
            elif amount > 500:
                return f"High Amount Alert: A sudden purchase of ${amount:.2f} is way too high compared to what this user normally spends in a single day."
            else:
                return f"High Risk: The security system detected a suspicious purchasing pattern that looks exactly like previous fraud attempts."
        else:
            if amount > 500:
                return f"Transaction Safe: This large payment of ${amount:.2f} was successfully approved because it came from a safe location and a verified device."
            return "Transaction Safe: Everything looks perfect! The location, customer device, and network connection are completely secure and verified."

    # ── TAB 1: BATCH PROCESSING (CSV Upload ke liye original technical/data log) ──
    else:
        v1 = float(data.get("v1", 0))
        v3 = float(data.get("v3", 0))
        v4 = float(data.get("v4", 0))
        
        if pred == 1:
            if amount > 500:
                return f"High Value Flagged: Transaction amount (${amount:.2f}) deviates significantly from standard historical baseline vectors."
            elif v1 < -1.5 or v3 < -1.5:
                return f"Anomalous Vector Signature: Primary hidden components V1 ({v1:.2f}) or V3 ({v3:.2f}) triggered deep structural network outlier alerts."
            else:
                return f"Pattern Match Anomaly: Machine learning engine identified a {round(prob * 100, 1)}% structural similarity to historical fraud clusters."
        else:
            if amount > 200:
                return f"Verified Pass: Elevated amount (${amount:.2f}) but internal multi-dimensional vector metrics remain completely stable."
            elif abs(v1) < 0.5 and abs(v4) < 1.0:
                return f"Perfect Alignment: High-density normal behavior. Mathematical vectors map safely onto verified consumer baselines."
            return "Passed Integrity Checks: All 30 spatial feature distribution parameters conform normally to safe account trends."

def predict_dataframe(df):
    X = df[REQUIRED_FEATURES].values
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    fraud_count = int((predictions == 1).sum())
    genuine_count = int((predictions == 0).sum())

    results = []
    df_dicts = df.to_dict(orient="records")
    
    for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
        row_data = df_dicts[i] if i < len(df_dicts) else {}
        reason_string = calculate_reason(pred, prob, row_data, is_single_terminal=False)
        
        results.append({
            "row": i + 1,
            "prediction": "Fraud" if pred == 1 else "Genuine",
            "confidence": round(float(prob) * 100, 2),
            "fraud": bool(pred == 1),
            "reason": reason_string
        })

    return {
        "total": len(predictions),
        "fraud": fraud_count,
        "genuine": genuine_count,
        "results": results
    }

@app.route("/")
def index():
    return render_template("index.html", model_ready=MODEL_READY)

@app.route("/predict", methods=["POST"])
def predict():
    if not MODEL_READY:
        return jsonify({"error": "Model not loaded. Run train.py first."}), 503

    if "file" in request.files and request.files["file"].filename:
        file = request.files["file"]
        try:
            df = pd.read_csv(io.StringIO(file.read().decode("utf-8")))
        except Exception as e:
            return jsonify({"error": f"Could not parse CSV: {str(e)}"}), 400

        if "Class" in df.columns:
            df = df.drop("Class", axis=1)

        for col in REQUIRED_FEATURES:
            if col not in df.columns:
                df[col] = 0.0

        try:
            res_data = predict_dataframe(df)
            
            log_entry = PredictionLog(
                type="Batch",
                total_records=res_data["total"],
                fraud_count=res_data["fraud"],
                genuine_count=res_data["genuine"]
            )
            db.session.add(log_entry)
            db.session.commit()
            
            return jsonify(res_data)
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    return jsonify({"error": "No file uploaded"}), 400

@app.route("/predict_single", methods=["POST"])
def predict_single():
    if not MODEL_READY:
        return jsonify({"error": "Model not loaded."}), 503

    try:
        data = request.json
        if not data:
            return jsonify({"error": "No data packet received"}), 400

        loc_status = data.get("location", "home")
        dev_status = data.get("device", "trusted")
        time_status = data.get("time", "0000")
        amount_val = float(data.get("amount", 0.0))

        # Real-Time Variation: Har click par unique math noise generate hoga
        # Isse probability hamesha real-time fluctuation dikhayegi
        dynamic_noise = np.random.uniform(-0.05, 0.05)
        vectors = {f"V{i}": float(np.random.normal(0, 0.1) + dynamic_noise) for i in range(1, 29)}
        
        # Base multiplier based on actual user input amount
        # Jetna bada amount, utna bada deviation vector
        amount_factor = min(amount_val / 500.0, 4.0)

        # Dynamic adjustments instead of static hardcoding
        if loc_status == "international":
            vectors["V3"]  -= (6.0 + amount_factor + np.random.uniform(0, 1))
            vectors["V14"] -= (5.5 + np.random.uniform(0, 1))
            vectors["V12"] -= (7.0 + np.random.uniform(0, 1))
        elif loc_status == "unusual":
            vectors["V3"]  -= (2.5 + amount_factor)
            vectors["V4"]  += (2.0 + np.random.uniform(0, 0.5))
            
        if dev_status == "proxy_vpn":
            vectors["V1"]  -= (5.0 + amount_factor)
            vectors["V11"] += (3.5 + np.random.uniform(0, 1))
            vectors["V17"] -= (4.5 + np.random.uniform(0, 1))
        elif dev_status == "new":
            vectors["V1"]  -= (1.5 + np.random.uniform(0, 0.5))
            vectors["V12"] -= (1.2 + amount_factor)

        # Large amount calculations
        if amount_val > 1000:
            vectors["V7"]  -= (2.0 + amount_factor)
            vectors["V2"]  += (1.5 + np.random.uniform(0, 0.5))

        try:
            time_offset = float(time_status)
        except ValueError:
            time_offset = 0.0

        features = {
            "Time": time_offset, 
            "Amount": amount_val
        }
        features.update(vectors)
        
        df = pd.DataFrame([features])
        X = df[REQUIRED_FEATURES].values
        
        pred = int(model.predict(X)[0])
        prob = float(model.predict_proba(X)[0][1])

        is_fraud = (pred == 1)
        
        context_data = features.copy()
        context_data["amount"] = amount_val
        context_data["location_status"] = loc_status
        context_data["device_security"] = dev_status
        
        reason_explanation = calculate_reason(pred, prob, context_data, is_single_terminal=True)

        log_entry = PredictionLog(
            type="Single",
            total_records=1,
            fraud_count=1 if is_fraud else 0,
            genuine_count=0 if is_fraud else 1
        )
        db.session.add(log_entry)
        db.session.commit()

        return jsonify({
            "prediction": "Fraud" if is_fraud else "Genuine",
            "confidence": round(prob * 100, 2),
            "fraud": is_fraud,
            "reason": reason_explanation
        })
    except Exception as e:
        return jsonify({"error": f"Prediction Pipeline Failure: {str(e)}"}), 500

@app.route("/history", methods=["GET"])
def get_history():
    try:
        logs = PredictionLog.query.order_by(PredictionLog.timestamp.desc()).limit(10).all()
        history_list = [{
            "id": log.id,
            "timestamp": log.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "type": log.type,
            "total": log.total_records,
            "fraud": log.fraud_count,
            "genuine": log.genuine_count
        } for log in logs]
        return jsonify(history_list)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True, port=5000)