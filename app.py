from flask import Flask, render_template, request
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

pipe = pickle.load(open('model/pipe.pkl', 'rb'))
df = pickle.load(open('model/df.pkl', 'rb'))

# ---------------- HOME PAGE ----------------
@app.route('/')
def index():
    return render_template(
        'index.html',
        companies=sorted(df['Company'].unique()),
        typenames=df['TypeName'].unique(),
        rams=sorted(df['Ram'].unique()),
        opsys=df['OpSys'].unique(),
        cpus=df['Cpu Name'].unique(),
        gpus=df['Gpu brand'].unique()
    )

# ---------------- PREDICT ----------------
@app.route('/predict', methods=['POST'])
def predict():

    try:
        # ---------- GET INPUTS SAFELY ----------
        company = request.form.get('company')
        typename = request.form.get('typename')
        ram = request.form.get('ram', 0)
        opsys = request.form.get('opsys')
        weight = request.form.get('weight', 0)
        touchscreen = request.form.get('touchscreen', 0)
        ips = request.form.get('ips', 0)
        ppi = request.form.get('ppi', 0)
        cpu = request.form.get('cpu')
        gpu = request.form.get('gpu')
        inches = request.form.get('inches', 0)
        x_res = request.form.get('x_res', 0)
        y_res = request.form.get('y_res', 0)

        # ---------- TYPE CONVERSION ----------
        ram = int(ram)
        weight = float(weight)
        touchscreen = int(touchscreen)
        ips = int(ips)
        ppi = float(ppi)
        inches = float(inches)
        x_res = int(x_res)
        y_res = int(y_res)

        # ---------- CREATE DATAFRAME (IMPORTANT FIX) ----------
        query = pd.DataFrame([[
            company, typename, inches, ram, opsys,
            weight, touchscreen, ips,
            x_res, y_res, ppi,
            cpu, gpu
        ]], columns=[
            'Company','TypeName','Inches','Ram','OpSys',
            'Weight','Touchscreen','IPS',
            'X_res','Y_res','ppi',
            'Cpu Name','Gpu brand'
        ])

        # ---------- PREDICTION ----------
        prediction = pipe.predict(query)[0]
        price = int(np.exp(prediction))

        return str(price)

    except Exception as e:
        return f"Error: {str(e)}"


if __name__ == "__main__":
    app.run(debug=True)