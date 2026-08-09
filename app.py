from flask import Flask, request, jsonify, render_template_string
import pandas as pd
import joblib

app = Flask(__name__)

rf_model = joblib.load('rf_regressor.joblib')
dt_model = joblib.load('dt_classifier.joblib')

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Sales Profit Machine Learning API</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; background-color: #f4f7f6; }
        .container { max-width: 600px; background: white; padding: 25px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        h2 { color: #333; }
        label { font-weight: bold; display: block; margin-top: 10px; }
        select, input { width: 100%; padding: 8px; margin-top: 5px; box-sizing: border-box; }
        button { background-color: #007bff; color: white; border: none; padding: 10px 15px; margin-top: 15px; border-radius: 4px; cursor: pointer; font-size: 16px; }
        button:hover { background-color: #0056b3; }
        .result { margin-top: 20px; padding: 15px; background: #e9ecef; border-radius: 4px; }
    </style>
</head>
<body>
    <div class="container">
        <h2>Sales Profit Predictor API</h2>
        <form action="/predict" method="post">
            <label>Category:</label>
            <select name="Category">
                <option value="Furniture">Furniture</option>
                <option value="Office Supplies">Office Supplies</option>
                <option value="Technology">Technology</option>
            </select>

            <label>Sub-Category:</label>
            <select name="Sub-Category">
                <option value="Phones">Phones</option>
                <option value="Chairs">Chairs</option>
                <option value="Storage">Storage</option>
                <option value="Tables">Tables</option>
                <option value="Binders">Binders</option>
                <option value="Paper">Paper</option>
                <option value="Accessories">Accessories</option>
                <option value="Copiers">Copiers</option>
            </select>

            <label>Sales Amount ($):</label>
            <input type="number" step="0.01" name="Sales" value="250.00" required>

            <label>Quantity:</label>
            <input type="number" name="Quantity" value="3" required>

            <label>Discount (0.00 to 0.80):</label>
            <input type="number" step="0.01" name="Discount" value="0.10" required>

            <button type="submit">Predict Profit & Profitability</button>
        </form>

        {% if predicted_profit is not none %}
        <div class="result">
            <h3>Prediction Results:</h3>
            <p><strong>Predicted Profit Amount (Random Forest):</strong> ${{ "%.2f"|format(predicted_profit) }}</p>
            <p><strong>Is Profitable? (Decision Tree):</strong> {{ "YES (Profitable)" if is_profitable == 1 else "NO (Loss-Making)" }}</p>
        </div>
        {% endif %}
    </div>
</body>
</html>
"""

@app.route('/', methods=['GET'])
def home():
    return render_template_string(HTML_TEMPLATE, predicted_profit=None, is_profitable=None)

@app.route('/predict', methods=['POST'])
def predict_ui():
    data = {
        'Category': [request.form['Category']],
        'Sub-Category': [request.form['Sub-Category']],
        'Sales': [float(request.form['Sales'])],
        'Quantity': [int(request.form['Quantity'])],
        'Discount': [float(request.form['Discount'])]
    }
    input_df = pd.DataFrame(data)
    predicted_profit = float(rf_model.predict(input_df)[0])
    is_profitable = int(dt_model.predict(input_df)[0])
    return render_template_string(HTML_TEMPLATE, predicted_profit=predicted_profit, is_profitable=is_profitable)

@app.route('/api/predict', methods=['POST'])
def predict_api():
    try:
        json_data = request.get_json()
        input_df = pd.DataFrame([json_data])
        predicted_profit = float(rf_model.predict(input_df)[0])
        is_profitable = int(dt_model.predict(input_df)[0])
        return jsonify({
            'status': 'success',
            'predicted_profit_amount': round(predicted_profit, 2),
            'is_profitable': bool(is_profitable),
            'profit_status_code': is_profitable
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
