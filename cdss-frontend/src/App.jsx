import { useState } from "react";
import axios from "axios";

const API_URL = "http://127.0.0.1:8000/predict/raw";

export default function App() {
  const [form, setForm] = useState({
    age: 28,
    sex: 0,
    cp: 3,
    trestbps: 105,
    chol: 165,
    fbs: 0,
    restecg: 0,
    thalach: 195,
    exang: 0,
    oldpeak: 0.0,
    slope: 1,
    ca: 0,
    thal: 1,
  });

  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleChange = (e) => {
    setForm({ ...form, [e.target.name]: Number(e.target.value) });
  };

  const handleSubmit = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await axios.post(API_URL, form);
      setResult(res.data);
    } catch (err) {
      setError("Prediction failed. Check backend.");
    }
    setLoading(false);
  };

  return (
    <div style={{ padding: 30, fontFamily: "Arial", maxWidth: 900, margin: "auto" }}>
      <h1>Clinical Decision Support System</h1>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 30 }}>
        
        {/* INPUT FORM */}
        <div>
          <h3>Patient Data</h3>
          {Object.keys(form).map((key) => (
            <div key={key} style={{ marginBottom: 8 }}>
              <label>{key}</label>
              <input
                name={key}
                type="number"
                step="any"
                value={form[key]}
                onChange={handleChange}
                style={{ width: "100%", padding: 6 }}
              />
            </div>
          ))}
          <button onClick={handleSubmit} disabled={loading}>
            {loading ? "Predicting..." : "Predict Risk"}
          </button>
          {error && <p style={{ color: "red" }}>{error}</p>}
        </div>

        {/* RESULTS */}
        <div>
          <h3>Prediction Result</h3>

          {result && (
            <>
              <p>
                <strong>Risk Probability:</strong>{" "}
                {(result.risk_probability * 100).toFixed(1)}%
              </p>

              <p>
                <strong>Risk Level:</strong>{" "}
                <span
                  style={{
                    color:
                      result.risk_level === "HIGH"
                        ? "red"
                        : result.risk_level === "MODERATE"
                        ? "orange"
                        : "green",
                    fontWeight: "bold",
                  }}
                >
                  {result.risk_level}
                </span>
              </p>

              <h4>Top Risk Factors</h4>
              <ul>
                {result.top_risk_factors.map((f, i) => (
                  <li key={i}>
                    <strong>{f.feature}</strong> — {f.direction} (
                    {f.impact})
                  </li>
                ))}
              </ul>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
